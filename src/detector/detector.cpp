#include "detector.hpp"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

constexpr float kConfThreshold = 0.2f;
constexpr float kNmsThreshold = 0.25f;
constexpr int kInputWidth = 416;
constexpr int kInputHeight = 416;

const std::vector<std::string> kVocClasses = {
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
};

const float kYoloV2Anchors[] = {
    1.08f, 1.19f,
    3.42f, 4.41f,
    6.63f, 11.38f,
    9.42f, 5.11f,
    16.62f, 10.52f
};

float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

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

Detector::Detector(const std::string &modelPath)
{
    net = cv::dnn::readNet(modelPath);
    if (net.empty()) {
        throw std::runtime_error("Failed to load ONNX model: " + modelPath);
    }
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

std::vector<Detection> Detector::detect(const cv::Mat &img)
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

    std::vector<Detection> detections;
    detections.reserve(indices.size());
    for (int idx : indices) {
        cv::Rect box = boxes[idx] & cv::Rect(0, 0, img.cols, img.rows);
        detections.push_back({kVocClasses[classIds[idx]], confidences[idx], box});
    }
    return detections;
}
