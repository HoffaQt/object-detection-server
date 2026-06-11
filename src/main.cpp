#include <iostream>
#include "httpServer/httpServer.hpp"

int main()
{
    HttpServer server(8080, "/home/lukas/git/opencv-server/models/tinyyolov2-8.onnx");
    server.start();

    std::cout << "Press Enter to stop..." << std::endl;
    std::cin.get();

    server.stop();
    return 0;
}