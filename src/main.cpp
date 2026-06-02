#include <iostream>
#include "httpServer.hpp"

int main()
{
    HttpServer server(8080);
    server.start();

    std::cout << "Press Enter to stop..." << std::endl;
    std::cin.get();

    server.stop();
    return 0;
}