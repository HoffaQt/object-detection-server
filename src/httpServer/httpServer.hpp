#ifndef HTTP_SERVER_HPP
#define HTTP_SERVER_HPP

#include "httplib.h"
#include "detector/detector.hpp"
#include <string>
#include <thread>

class HttpServer
{
public:
    explicit HttpServer(int port, const std::string &modelPath);
    ~HttpServer();

    void start();
    void stop();

private:
    int port;
    httplib::Server svr;
    std::thread serverThread;
    Detector detector;
    int imageIndex = 0;
};

#endif // HTTP_SERVER_HPP