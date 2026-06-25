#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "../shapematcherengine.h"

struct TemplateTrainRequest {
    cv::Rect roi;
    int pyramidLevels = 4;
    double minContrast = 25.0;
    double angleStartDeg = -45.0;
    double angleExtentDeg = 90.0;
    double angleStepDeg = 2.0;
};

struct TemplateModelSummary {
    cv::Size modelSize;
    int pyramidLevels = 0;
    int basePointCount = 0;
    double angleStartDeg = 0.0;
    double angleEndDeg = 0.0;
    double angleStepDeg = 0.0;
};

struct TemplateMatchRequest {
    double minScore = 0.62;
    int maxMatches = 1;
    double maxOverlap = 0.45;
    int coarseStride = 2;
    bool subpixel = true;
    cv::Rect searchRoi;
};

struct TemplateMatchResult {
    cv::Point2d center;
    double angleDeg = 0.0;
    double score = 0.0;
    int matchedPoints = 0;
    double elapsedMs = 0.0;
    std::string diagnostics;
    std::array<cv::Point2d, 4> corners {};
};

class TemplateMatchingAlgorithm
{
public:
    virtual ~TemplateMatchingAlgorithm() = default;

    virtual void reset() = 0;
    virtual bool isTrained() const = 0;
    virtual bool train(const cv::Mat &image,
                       const TemplateTrainRequest &request,
                       TemplateModelSummary *summary,
                       std::string *errorMessage) = 0;
    virtual std::vector<TemplateMatchResult> match(const cv::Mat &image,
                                                   const TemplateMatchRequest &request,
                                                   std::string *errorMessage) const = 0;
    virtual std::vector<cv::Point2d> templateFeaturePoints() const = 0;
    virtual std::vector<std::vector<cv::Point2d>> templateFeaturePyramidPoints() const = 0;
    virtual std::vector<cv::Point2d> transformedFeaturePoints(const TemplateMatchResult &match) const = 0;
};

class ShapeBasedTemplateMatchingAlgorithm : public TemplateMatchingAlgorithm
{
public:
    void reset() override;
    bool isTrained() const override;
    bool train(const cv::Mat &image,
               const TemplateTrainRequest &request,
               TemplateModelSummary *summary,
               std::string *errorMessage) override;
    std::vector<TemplateMatchResult> match(const cv::Mat &image,
                                           const TemplateMatchRequest &request,
                                           std::string *errorMessage) const override;
    std::vector<cv::Point2d> templateFeaturePoints() const override;
    std::vector<std::vector<cv::Point2d>> templateFeaturePyramidPoints() const override;
    std::vector<cv::Point2d> transformedFeaturePoints(const TemplateMatchResult &match) const override;

private:
    ShapeMatcherEngine m_engine;
};

std::unique_ptr<TemplateMatchingAlgorithm> createDefaultTemplateMatchingAlgorithm();
