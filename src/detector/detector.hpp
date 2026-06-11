#ifndef DETECTOR_HPP
#define DETECTOR_HPP

#include <opencv2/dnn.hpp>
#include <mutex>
#include <string>
#include <vector>

struct Detection
{
    std::string className;
    float confidence;
    cv::Rect box;
};

class Detector
{
public:
    explicit Detector(const std::string &modelPath);

    /// @brief Runs inference on the given image and returns detected objects.
    std::vector<Detection> detect(const cv::Mat &img);

private:
    cv::dnn::Net net;
    std::mutex netMutex;
};

#endif // DETECTOR_HPP
