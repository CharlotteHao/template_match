#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

class ShapeMatcherEngine
{
public:
    ShapeMatcherEngine();
    ~ShapeMatcherEngine();

    struct TrainParams {
        int pyramidLevels = 4;
        double angleStartDeg = -45.0;
        double angleExtentDeg = 90.0;
        double angleStepDeg = 2.0;
        double minContrast = 25.0;
        int maxPointsPerLevel = 2500;
        int minPointDistance = 2;
        bool ignorePolarity = true;
    };

    struct MatchParams {
        double minScore = 0.62;
        int maxMatches = 1;
        double maxOverlap = 0.45;
        int coarseStride = 2;
        int coarseCandidateLimit = 220;
        bool subpixel = true;
        int timeoutMs = 2500;
    };

    struct Match {
        cv::Point2d center;
        double angleDeg = 0.0;
        double score = 0.0;
        int matchedPoints = 0;
        double elapsedMs = 0.0;
        std::string diagnostics;
        std::array<cv::Point2d, 4> corners {};
    };

    bool train(const cv::Mat &image, const cv::Rect &roi, const TrainParams &params, std::string *errorMessage = nullptr);
    std::vector<Match> match(const cv::Mat &image, const MatchParams &params, std::string *errorMessage = nullptr) const;

    bool isTrained() const;
    int pyramidLevelCount() const;
    int modelPointCount(int level = 0) const;
    std::vector<cv::Point2d> modelFeaturePoints(int level = 0) const;
    std::vector<std::vector<cv::Point2d>> modelFeaturePyramidPoints() const;
    std::vector<cv::Point2d> transformedFeaturePoints(const cv::Point2d &center,
                                                      double angleDeg,
                                                      int level = 0) const;
    cv::Size modelSize() const;
    TrainParams trainParams() const;
    double scoreAt(const cv::Mat &image, const cv::Point2d &center, double angleDeg, int *matchedPoints = nullptr) const;
    double scoreAtLevel(const cv::Mat &image,
                        int level,
                        const cv::Point2d &center,
                        double angleDeg,
                        int *matchedPoints = nullptr) const;

private:
    struct ModelPoint {
        float x = 0.0f;
        float y = 0.0f;
        float nx = 0.0f;
        float ny = 0.0f;
        float weight = 1.0f;
    };

    struct LevelModel {
        int level = 0;
        cv::Size size;
        cv::Point2f center;
        std::vector<ModelPoint> points;
        double totalWeight = 0.0;
    };

    struct ImageLevel {
        cv::Mat gray;
        cv::Mat mag;
        cv::Mat unitX;
        cv::Mat unitY;
        double minMag = 0.0;
    };

    struct Candidate {
        cv::Point2d center;
        double angleDeg = 0.0;
        double score = 0.0;
        int matchedPoints = 0;
    };

    struct ScoreResult {
        double score = 0.0;
        int matchedPoints = 0;
    };

    struct VoteTemplate {
        cv::Mat weight;
        cv::Mat cos2;
        cv::Mat sin2;
        cv::Point2d centerInTemplate;
        double angleDeg = 0.0;
        double totalWeight = 0.0;
    };

    struct SearchImageData {
        const uchar *sourceData = nullptr;
        std::size_t sourceStep = 0;
        int sourceType = -1;
        cv::Size sourceSize;
        int requestedLevels = 0;
        double minContrast = 0.0;
        bool reused = false;

        cv::Mat gray;
        std::vector<cv::Mat> grayPyramid;
        std::vector<ImageLevel> imagePyramid;

        bool topVoteImagesReady = false;
        int topVoteLevel = -1;
        cv::Mat topEdgeMask;
        cv::Mat topCos2Image;
        cv::Mat topSin2Image;

        bool poseReady = false;
        double poseScale = 1.0;
        cv::Mat poseGray;
        std::vector<cv::Point2f> posePoints;
        cv::Mat poseDesc;
    };

    static cv::Mat makeGray8(const cv::Mat &image);
    static std::vector<cv::Mat> buildPyramid(const cv::Mat &gray, int levels);
    static ImageLevel makeImageLevel(const cv::Mat &gray, double minContrast, int level);
    static double normalizeAngleDeg(double angle);

    LevelModel buildLevelModel(const cv::Mat &grayLevel,
                               int level,
                               const TrainParams &params,
                               const cv::Point2f &modelCenter) const;
    ScoreResult evaluateCandidate(const ImageLevel &imageLevel,
                                  const LevelModel &modelLevel,
                                  const cv::Point2d &center,
                                  double angleDeg,
                                  double rejectionScore = -1.0) const;
    std::vector<Candidate> nonMaxSuppress(const std::vector<Candidate> &candidates,
                                          int maxCount,
                                          double maxOverlap,
                                          int level) const;
    std::vector<Candidate> keepDiverseAndStrong(const std::vector<Candidate> &candidates,
                                                int maxCount,
                                                double maxOverlap,
                                                int level) const;
    SearchImageData &prepareSearchData(const cv::Mat &image) const;
    void ensureTopVoteImages(SearchImageData *searchData, int topLevel) const;
    void ensureSearchPoseFeatures(SearchImageData *searchData) const;
    std::vector<VoteTemplate> buildVoteTemplates(int topLevel) const;
    const std::vector<VoteTemplate> &voteTemplatesForTopLevel(int topLevel) const;
    Candidate refineSubpixel(const std::vector<ImageLevel> &imagePyramid,
                             const Candidate &candidate,
                             double finalAngleStepDeg) const;
    double grayConsistencyScore(const cv::Mat &gray, const Candidate &candidate) const;
    std::vector<Candidate> estimateGlobalPoseSeeds(const SearchImageData &searchData,
                                                   int topLevel,
                                                   const ImageLevel &topImage,
                                                   const LevelModel &topModel) const;
    Match makeMatch(const Candidate &candidate, double elapsedMs, const std::string &diagnostics) const;
    double rotatedOverlap(const Candidate &a, const Candidate &b, int level) const;
    std::array<cv::Point2d, 4> makeCorners(const cv::Point2d &center, double angleDeg) const;

    TrainParams m_trainParams;
    std::vector<LevelModel> m_levels;
    cv::Size m_modelSize;
    cv::Point2d m_modelCenter;
    cv::Size m_trainingImageSize;
    cv::Point2d m_referenceCenter;
    cv::Mat m_templateGray32;
    cv::Mat m_poseGray;
    std::vector<cv::Point2f> m_poseTrainPoints;
    cv::Mat m_poseTrainDesc;
    double m_poseScale = 1.0;
    std::uint64_t m_trainingImageHash = 0;
    mutable SearchImageData m_searchCache;
    mutable int m_voteTemplateLevel = -1;
    mutable std::vector<VoteTemplate> m_voteTemplates;
};
