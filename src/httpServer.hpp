#ifndef HTTP_SERVER_HPP
#define HTTP_SERVER_HPP

#include "httplib.h"
#include <opencv2/dnn.hpp>
#include <mutex>
#include <string>
#include <thread>

class HttpServer
{
private:
    int port;
    httplib::Server svr;
    std::thread serverThread;
    cv::dnn::Net net;
    std::mutex netMutex;

    void detectAndLog(const cv::Mat &img);

public:
    explicit HttpServer(int port = 8080);
    ~HttpServer();

    void start();
    void stop();
};

#endif // HTTP_SERVER_HPP