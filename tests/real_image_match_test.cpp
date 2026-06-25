#include <cmath>
#include <iostream>
#include <string>

#include <opencv2/core/ocl.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "../shapematcherengine.h"

namespace {
double angleError(double a, double b)
{
    double diff = a - b;
    while (diff <= -180.0) {
        diff += 360.0;
    }
    while (diff > 180.0) {
        diff -= 360.0;
    }
    return std::abs(diff);
}
}

int main(int argc, char *argv[])
{
    cv::ocl::setUseOpenCL(false);
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);

    const std::string templatePath = argc > 1
                                         ? argv[1]
                                         : "D:/projects/Shape-Based_Matching/rotated_15deg/data_1_rot_015.bmp";
    const std::string searchPath = argc > 2
                                       ? argv[2]
                                       : "D:/projects/Shape-Based_Matching/rotated_15deg/data_1_rot_030.bmp";

    const cv::Mat templateImage = cv::imread(templatePath, cv::IMREAD_GRAYSCALE);
    const cv::Mat searchImage = cv::imread(searchPath, cv::IMREAD_GRAYSCALE);
    if (templateImage.empty() || searchImage.empty()) {
        std::cerr << "failed to load input images\n";
        return 2;
    }

    const int x = argc > 3 ? std::stoi(argv[3]) : 805;
    const int y = argc > 4 ? std::stoi(argv[4]) : 2455;
    const int w = argc > 5 ? std::stoi(argv[5]) : 539;
    const int h = argc > 6 ? std::stoi(argv[6]) : 1070;
    const cv::Rect roi(x, y, w, h);

    ShapeMatcherEngine engine;
    ShapeMatcherEngine::TrainParams trainParams;
    trainParams.pyramidLevels = 5;
    trainParams.angleStartDeg = -45.0;
    trainParams.angleExtentDeg = 90.0;
    trainParams.angleStepDeg = 2.0;
    trainParams.minContrast = 25.0;
    trainParams.maxPointsPerLevel = 2800;
    trainParams.minPointDistance = 2;
    trainParams.ignorePolarity = true;

    std::string error;
    if (!engine.train(templateImage, roi, trainParams, &error)) {
        std::cerr << "train failed: " << error << '\n';
        return 3;
    }

    ShapeMatcherEngine::MatchParams matchParams;
    matchParams.minScore = 0.55;
    matchParams.maxMatches = 1;
    matchParams.maxOverlap = 0.45;
    matchParams.coarseStride = 2;
    matchParams.coarseCandidateLimit = 160;
    matchParams.subpixel = true;
    matchParams.timeoutMs = 12000;

    const auto matches = engine.match(searchImage, matchParams, &error);
    if (matches.empty()) {
        std::cerr << "match failed: " << error << '\n';
        return 4;
    }

    const auto &best = matches.front();
    std::cout << "score=" << best.score
              << " center=(" << best.center.x << "," << best.center.y << ")"
              << " angle=" << best.angleDeg
              << " angleErrorTo15=" << angleError(best.angleDeg, 15.0)
              << " points=" << best.matchedPoints
              << " elapsedMs=" << best.elapsedMs
              << '\n';

    if (best.score < 0.55 || angleError(best.angleDeg, 15.0) > 3.0 || best.elapsedMs > 12000.0) {
        std::cerr << "real-image check failed\n";
        return 5;
    }

    return 0;
}
