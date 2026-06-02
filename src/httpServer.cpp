#include <httpServer.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <mutex>
#include <vector>

// Anonymous namespace for helper functions and constants
namespace {

constexpr float kConfThreshold = 0.2f;
constexpr float kNmsThreshold = 0.25f;
constexpr int kInputWidth = 416;
constexpr int kInputHeight = 416;

/// @brief VOC class names as defined in the original YOLOv2 paper.
const std::vector<std::string> kVocClasses = {
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
};

/// @brief YOLOv2 anchors for the VOC dataset, as defined in the original YOLOv2 paper.
const float kYoloV2Anchors[] = {
    1.08f, 1.19f,
    3.42f, 4.41f,
    6.63f, 11.38f,
    9.42f, 5.11f,
    16.62f, 10.52f
};

/// @brief Computes the sigmoid of a value.
/// @param x Input value.
/// @return Sigmoid of the input value.
float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

/// @brief Computes the softmax of a set of values.
/// @param values Pointer to the input values.
/// @param count Number of input values.
/// @return A vector containing the softmax probabilities.
std::vector<float> softmax(const float *values, int count)
{
    std::vector<float> probs(count);
    float maxVal = values[0];
    for (int i = 1; i < count; ++i) {
        maxVal = std::max(maxVal, values[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        probs[i] = std::exp(values[i] - maxVal);
        sum += probs[i];
    }

    if (sum > 0.0f) {
        for (float &p : probs) {
            p /= sum;
        }
    }

    return probs;
}

} // namespace

/// @brief Constructs an HTTP server.
/// @param port Port number to listen on.
HttpServer::HttpServer(int port) : port(port)
{
    net = cv::dnn::readNet("/home/lukas/git/opencv-server/models/tinyyolov2-8.onnx"); // Load the ONNX model
    if (net.empty()) {
        throw std::runtime_error("Failed to load ONNX model: /home/lukas/git/opencv-server/models/tinyyolov2-8.onnx");
    }
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    // POST /image — receive a JPEG from the ESP32 and decode it
    svr.Post("/image", [this](const httplib::Request &req, httplib::Response &res){
        std::vector<uchar> buf(req.body.begin(), req.body.end());
        cv::Mat img = cv::imdecode(buf, cv::IMREAD_COLOR);
        if (img.empty()) {
            res.status = 400;
            res.set_content("Failed to decode image", "text/plain");
            return;
        }

        std::cout << "Received image: " << img.cols << "x" << img.rows << std::endl;

        try {
            detectAndLog(img);
            res.set_content("OK", "text/plain");
        } catch (const std::exception &e) {
            std::cerr << "Detection error: " << e.what() << std::endl;
            res.status = 500;
            res.set_content("Detection failed", "text/plain");
        }
    });

    // GET /health — simple health check
    svr.Get("/health", [](const httplib::Request &, httplib::Response &res)
            { res.set_content("OK", "text/plain"); });
}

/// @brief Destructs the HTTP server, ensuring it is stopped.
HttpServer::~HttpServer()
{
    stop();
}

/// @brief Starts the HTTP server in a separate thread.
void HttpServer::start()
{
    std::cout << "Server listening on port " << port << std::endl;
    serverThread = std::thread([this]()
                               { svr.listen("0.0.0.0", port); });
}

/// @brief Stops the HTTP server and joins the server thread.
void HttpServer::stop()
{
    svr.stop();
    if (serverThread.joinable())
        serverThread.join();
}

/// @brief Performs object detection on the given image and logs the results.
/// @param img Input image.
void HttpServer::detectAndLog(const cv::Mat &img)
{
    std::lock_guard<std::mutex> lock(netMutex);

    cv::Mat blob;
    cv::dnn::blobFromImage(img, blob, 1.0, cv::Size(kInputWidth, kInputHeight), cv::Scalar(), true, false);
    net.setInput(blob);

    std::vector<cv::Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());

    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    std::vector<int> classIds;

    constexpr int boxesPerCell = 5;
    const int classCount = static_cast<int>(kVocClasses.size());
    const int channelStride = 5 + classCount;

    for (const cv::Mat &out : outputs) {
        if (out.dims != 4) {
            continue;
        }

        const int gridH = out.size[2];
        const int gridW = out.size[3];

        for (int cy = 0; cy < gridH; ++cy) {
            for (int cx = 0; cx < gridW; ++cx) {
                for (int b = 0; b < boxesPerCell; ++b) {
                    const int base = b * channelStride;
                    auto outAt = [&](int c) {
                        const int idx[] = {0, c, cy, cx};
                        return out.at<float>(idx);
                    };

                    const float tx = outAt(base + 0);
                    const float ty = outAt(base + 1);
                    const float tw = outAt(base + 2);
                    const float th = outAt(base + 3);
                    const float to = outAt(base + 4);

                    float classLogits[20];
                    for (int c = 0; c < classCount; ++c) {
                        classLogits[c] = outAt(base + 5 + c);
                    }

                    const auto classProbs = softmax(classLogits, classCount);
                    const auto bestIt = std::max_element(classProbs.begin(), classProbs.end());
                    const int classId = static_cast<int>(std::distance(classProbs.begin(), bestIt));
                    const float objectness = sigmoid(to);
                    const float confidence = objectness * (*bestIt);

                    if (confidence < kConfThreshold) {
                        continue;
                    }

                    const float bx = (sigmoid(tx) + static_cast<float>(cx)) / static_cast<float>(gridW);
                    const float by = (sigmoid(ty) + static_cast<float>(cy)) / static_cast<float>(gridH);
                    const float bw = (std::exp(tw) * kYoloV2Anchors[b * 2 + 0]) / static_cast<float>(gridW);
                    const float bh = (std::exp(th) * kYoloV2Anchors[b * 2 + 1]) / static_cast<float>(gridH);

                    const int left = static_cast<int>((bx - bw * 0.5f) * static_cast<float>(img.cols));
                    const int top = static_cast<int>((by - bh * 0.5f) * static_cast<float>(img.rows));
                    const int width = static_cast<int>(bw * static_cast<float>(img.cols));
                    const int height = static_cast<int>(bh * static_cast<float>(img.rows));

                    boxes.emplace_back(left, top, width, height);
                    confidences.push_back(confidence);
                    classIds.push_back(classId);
                }
            }
        }
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, kConfThreshold, kNmsThreshold, indices);

    if (indices.empty()) {
        std::cout << "Detections: none" << std::endl;
        return;
    }

    // TODO: Send detections to hub or esp32 instead of just logging
    std::cout << "Detections (" << indices.size() << "):" << std::endl;
    for (int idx : indices) {
        cv::Rect box = boxes[idx] & cv::Rect(0, 0, img.cols, img.rows);
        std::cout << " - " << kVocClasses[classIds[idx]]
                  << " conf=" << confidences[idx]
                  << " box=[" << box.x << "," << box.y << "," << box.width << "," << box.height << "]"
                  << std::endl;
    }
}