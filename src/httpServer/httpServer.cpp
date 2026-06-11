#include "httpServer.hpp"
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <filesystem>
#include <time.h>

/// @brief Constructs an HTTP server.
/// @param port Port number to listen on.
/// @param modelPath Path to the ONNX model file.
HttpServer::HttpServer(int port, const std::string &modelPath) : port(port), detector(modelPath)
{
    // POST /image — receive a JPEG from the ESP32 and decode it
    svr.Post("/image", [this](const httplib::Request &req, httplib::Response &res) {
        std::vector<uchar> buf(req.body.begin(), req.body.end());
        cv::Mat img = cv::imdecode(buf, cv::IMREAD_COLOR);
        std::string response = std::string();

        std::time_t now = std::time(nullptr);
        char timeStr[20];
        std::strftime(timeStr, sizeof(timeStr), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
        std::string timestamp = "[" + std::string(timeStr) + "]";

        if (img.empty()) 
        {
            res.status = 400;
            res.set_content("Failed to decode image", "text/plain");
            return;
        }

        std::cout << "Received image: " << img.cols << "x" << img.rows << std::endl;

        // Save to temp/ (keep last 5)
        {
            std::filesystem::create_directories("../temp");
            std::string filename = "../temp/image_" + std::to_string(imageIndex) + ".jpg";
            cv::imwrite(filename, img);
            imageIndex = (imageIndex + 1) % 5;
        }
        
        try {
            const auto detections = detector.detect(img);
            if (detections.empty()) 
            {
                std::cout << timestamp << " Detections: none" << std::endl;
            } 
            else 
            {
                std::cout << timestamp << " Detections (" << detections.size() << "):" << std::endl;
                response = "{\n";
                
                for (const auto &d : detections) 
                {
                    std::cout << " - " << d.className
                              << " conf=" << d.confidence
                              << " box=[" << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height << "]"
                              << std::endl;
                    response += "  {\n";
                    response += "    \"class\": \"" + d.className + "\",\n";
                    response += "    \"confidence\": " + std::to_string(d.confidence) + ",\n";
                    response += "  },\n";
                }
                response += "}\n";
            }
            res.set_content(response, "application/json");
        } 
        catch (const std::exception &e) {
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
    struct ifaddrs *ifaddr;
    if (getifaddrs(&ifaddr) == 0) {
        for (struct ifaddrs *ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next) {
            if (ifa->ifa_addr == nullptr) continue;
            if (ifa->ifa_addr->sa_family != AF_INET) continue;
            if (ifa->ifa_flags & IFF_LOOPBACK) continue;
            char host[INET_ADDRSTRLEN];
            void *addr = &((struct sockaddr_in *)ifa->ifa_addr)->sin_addr;
            inet_ntop(AF_INET, addr, host, sizeof(host));
            std::cout << "Server listening on http://" << host << ":" << port << std::endl;
        }
        freeifaddrs(ifaddr);
    }
    std::cout << "Server listening on http://localhost:" << port << std::endl;
    std::cout << "Server listening on http://127.0.0.1:" << port << std::endl;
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