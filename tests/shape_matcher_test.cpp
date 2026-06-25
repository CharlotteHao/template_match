#include <cmath>
#include <iostream>

#include <opencv2/core/ocl.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "../shapematcherengine.h"

namespace {
cv::Mat makeTemplate()
{
    cv::Mat image(140, 180, CV_8UC3, cv::Scalar(42, 42, 42));
    std::vector<cv::Point> body = {
        {38, 34}, {136, 24}, {152, 58}, {126, 106}, {54, 116}, {26, 78}
    };
    cv::fillPoly(image, std::vector<std::vector<cv::Point>>{body}, cv::Scalar(190, 190, 190), cv::LINE_AA);
    cv::circle(image, {76, 70}, 18, cv::Scalar(45, 45, 45), -1, cv::LINE_AA);
    cv::line(image, {105, 42}, {138, 82}, cv::Scalar(35, 35, 35), 5, cv::LINE_AA);
    cv::rectangle(image, {34, 30}, {155, 118}, cv::Scalar(74, 74, 74), 2, cv::LINE_AA);
    return image;
}

cv::Mat placeTemplate(const cv::Mat &templ, cv::Point2d targetCenter, double angleDeg)
{
    cv::Mat search(480, 640, CV_8UC3, cv::Scalar(58, 58, 58));
    cv::Mat noise(search.size(), search.type());
    cv::randn(noise, cv::Scalar::all(0), cv::Scalar::all(3));
    cv::add(search, noise, search);

    const cv::Point2d center((templ.cols - 1) * 0.5, (templ.rows - 1) * 0.5);
    cv::Mat affine = cv::getRotationMatrix2D(center, angleDeg, 1.0);
    affine.at<double>(0, 2) += targetCenter.x - center.x;
    affine.at<double>(1, 2) += targetCenter.y - center.y;

    cv::Mat warped(search.size(), search.type(), cv::Scalar(58, 58, 58));
    cv::warpAffine(templ, warped, affine, search.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(58, 58, 58));

    cv::Mat maskGray;
    cv::cvtColor(warped, maskGray, cv::COLOR_BGR2GRAY);
    cv::Mat mask = maskGray != 58;
    warped.copyTo(search, mask);
    return search;
}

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

cv::Mat makeLargeSelfMatchImage()
{
    cv::Mat image(760, 720, CV_8UC3, cv::Scalar(34, 34, 34));
    cv::rectangle(image, {0, 0}, {719, 759}, cv::Scalar(48, 48, 48), -1);
    cv::ellipse(image, {355, 380}, {235, 235}, 0.0, 0.0, 360.0, cv::Scalar(206, 206, 206), 26, cv::LINE_AA);
    cv::ellipse(image, {355, 380}, {164, 164}, 0.0, 0.0, 360.0, cv::Scalar(12, 12, 12), 20, cv::LINE_AA);

    for (int i = 0; i < 22; ++i) {
        const double angle = i * 360.0 / 22.0 + 7.0;
        const double rad = angle * 3.14159265358979323846 / 180.0;
        const cv::Point center(static_cast<int>(std::round(355 + std::cos(rad) * 212.0)),
                               static_cast<int>(std::round(380 + std::sin(rad) * 212.0)));
        cv::circle(image, center, 15 + (i % 3), cv::Scalar(8, 8, 8), -1, cv::LINE_AA);
    }

    cv::circle(image, {178, 354}, 18, cv::Scalar(18, 18, 18), -1, cv::LINE_AA);
    cv::circle(image, {184, 405}, 24, cv::Scalar(224, 224, 224), -1, cv::LINE_AA);
    cv::circle(image, {184, 405}, 13, cv::Scalar(38, 38, 38), -1, cv::LINE_AA);
    cv::circle(image, {176, 460}, 18, cv::Scalar(20, 20, 20), -1, cv::LINE_AA);
    cv::line(image, {143, 318}, {153, 520}, cv::Scalar(228, 228, 228), 5, cv::LINE_AA);
    cv::putText(image, "A04", {116, 505}, cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(16, 16, 16), 3, cv::LINE_AA);
    return image;
}
}

int main()
{
    cv::ocl::setUseOpenCL(false);
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);

    const cv::Mat templ = makeTemplate();
    const cv::Point2d expectedCenter(352.35, 244.70);
    const double expectedAngle = 17.4;
    const cv::Mat search = placeTemplate(templ, expectedCenter, expectedAngle);

    ShapeMatcherEngine engine;
    ShapeMatcherEngine::TrainParams trainParams;
    trainParams.pyramidLevels = 4;
    trainParams.angleStartDeg = -30.0;
    trainParams.angleExtentDeg = 60.0;
    trainParams.angleStepDeg = 2.0;
    trainParams.minContrast = 18.0;

    std::string error;
    if (!engine.train(templ, cv::Rect(0, 0, templ.cols, templ.rows), trainParams, &error)) {
        std::cerr << "train failed: " << error << '\n';
        return 2;
    }

    ShapeMatcherEngine::MatchParams matchParams;
    matchParams.minScore = 0.45;
    matchParams.maxMatches = 1;
    matchParams.coarseStride = 2;
    matchParams.subpixel = true;
    matchParams.timeoutMs = 10000;

    const auto matches = engine.match(search, matchParams, &error);
    if (matches.empty()) {
        std::cerr << "match failed: " << error << '\n';
        return 3;
    }

    const auto &best = matches.front();
    const double centerError = cv::norm(best.center - expectedCenter);
    const double rotError = angleError(best.angleDeg, expectedAngle);

    std::cout << "score=" << best.score
              << " center=(" << best.center.x << "," << best.center.y << ")"
              << " centerError=" << centerError
              << " angle=" << best.angleDeg
              << " angleError=" << rotError
              << " points=" << best.matchedPoints
              << '\n';

    if (centerError > 2.0 || rotError > 1.2 || best.score < 0.45) {
        std::cerr << "accuracy check failed\n";
        return 4;
    }

    const cv::Mat selfImage = makeLargeSelfMatchImage();
    const cv::Rect selfRoi(133, 319, 96, 218);
    ShapeMatcherEngine selfEngine;
    ShapeMatcherEngine::TrainParams selfTrainParams;
    selfTrainParams.pyramidLevels = 4;
    selfTrainParams.angleStartDeg = -45.0;
    selfTrainParams.angleExtentDeg = 90.0;
    selfTrainParams.angleStepDeg = 2.0;
    selfTrainParams.minContrast = 20.0;
    selfTrainParams.maxPointsPerLevel = 2800;

    if (!selfEngine.train(selfImage, selfRoi, selfTrainParams, &error)) {
        std::cerr << "self train failed: " << error << '\n';
        return 5;
    }

    const cv::Point2d expectedSelfCenter(selfRoi.x + (selfRoi.width - 1) * 0.5,
                                         selfRoi.y + (selfRoi.height - 1) * 0.5);
    int exactPoints = 0;
    const double exactScore = selfEngine.scoreAt(selfImage, expectedSelfCenter, 0.0, &exactPoints);
    const int topSelfLevel = selfEngine.pyramidLevelCount() - 1;
    int topExactPoints = 0;
    const double topExactScore = selfEngine.scoreAtLevel(selfImage,
                                                        topSelfLevel,
                                                        expectedSelfCenter * (1.0 / (1 << topSelfLevel)),
                                                        0.0,
                                                        &topExactPoints);
    int topGridPoints = 0;
    const cv::Point2d topGridCenter(std::round(expectedSelfCenter.x * (1.0 / (1 << topSelfLevel))),
                                    std::round(expectedSelfCenter.y * (1.0 / (1 << topSelfLevel))));
    const double topGridScore = selfEngine.scoreAtLevel(selfImage,
                                                       topSelfLevel,
                                                       topGridCenter,
                                                       0.0,
                                                       &topGridPoints);
    std::cout << " exactSelfScore=" << exactScore
              << " exactSelfPoints=" << exactPoints
              << " topExactScore=" << topExactScore
              << " topExactPoints=" << topExactPoints
              << " topGridScore=" << topGridScore
              << " topGridPoints=" << topGridPoints
              << '\n';

    ShapeMatcherEngine::MatchParams selfMatchParams;
    selfMatchParams.minScore = 0.62;
    selfMatchParams.maxMatches = 1;
    selfMatchParams.coarseStride = 2;
    selfMatchParams.subpixel = true;
    selfMatchParams.coarseCandidateLimit = 600;
    selfMatchParams.timeoutMs = 10000;

    const auto selfMatches = selfEngine.match(selfImage, selfMatchParams, &error);
    if (selfMatches.empty()) {
        std::cerr << "self match failed: " << error << '\n';
        selfMatchParams.minScore = 0.0;
        const auto relaxed = selfEngine.match(selfImage, selfMatchParams, &error);
        if (!relaxed.empty()) {
            const double relaxedError = cv::norm(relaxed.front().center - expectedSelfCenter);
            std::cerr << " relaxedSelf score=" << relaxed.front().score
                      << " center=(" << relaxed.front().center.x << "," << relaxed.front().center.y << ")"
                      << " centerError=" << relaxedError
                      << " angle=" << relaxed.front().angleDeg
                      << '\n';
        }
        return 6;
    }

    const double selfCenterError = cv::norm(selfMatches.front().center - expectedSelfCenter);
    std::cout << " selfScore=" << selfMatches.front().score
              << " selfCenterError=" << selfCenterError
              << " selfAngle=" << selfMatches.front().angleDeg
              << '\n';

    if (selfCenterError > 1.5 || std::abs(selfMatches.front().angleDeg) > 0.8 || selfMatches.front().score < 0.80) {
        std::cerr << "self-match check failed\n";
        return 7;
    }

    return 0;
}
