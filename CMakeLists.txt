cmake_minimum_required(VERSION 3.14)
project(opencv_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

add_executable(opencv_server
    src/main.cpp
    src/httpServer/httpServer.cpp
    src/detector/detector.cpp
)

target_include_directories(opencv_server PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/includes
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(opencv_server PRIVATE
    ${OpenCV_LIBS}
)
