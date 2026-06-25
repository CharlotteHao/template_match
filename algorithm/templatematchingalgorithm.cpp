#include "templatematchingalgorithm.h"

void ShapeBasedTemplateMatchingAlgorithm::reset()
{
    m_engine = ShapeMatcherEngine();
}

bool ShapeBasedTemplateMatchingAlgorithm::isTrained() const
{
    return m_engine.isTrained();
}

bool ShapeBasedTemplateMatchingAlgorithm::train(const cv::Mat &image,
                                                const TemplateTrainRequest &request,
                                                TemplateModelSummary *summary,
                                                std::string *errorMessage)
{
    ShapeMatcherEngine::TrainParams params;
    params.pyramidLevels = request.pyramidLevels;
    params.minContrast = request.minContrast;
    params.angleStartDeg = request.angleStartDeg;
    params.angleExtentDeg = request.angleExtentDeg;
    params.angleStepDeg = request.angleStepDeg;
    params.maxPointsPerLevel = 2800;
    params.minPointDistance = 2;
    params.ignorePolarity = true;

    if (!m_engine.train(image, request.roi, params, errorMessage)) {
        return false;
    }

    if (summary) {
        summary->modelSize = m_engine.modelSize();
        summary->pyramidLevels = m_engine.pyramidLevelCount();
        summary->basePointCount = m_engine.modelPointCount(0);
        summary->angleStartDeg = request.angleStartDeg;
        summary->angleEndDeg = request.angleStartDeg + request.angleExtentDeg;
        summary->angleStepDeg = request.angleStepDeg;
    }
    return true;
}

std::vector<TemplateMatchResult> ShapeBasedTemplateMatchingAlgorithm::match(const cv::Mat &image,
                                                                            const TemplateMatchRequest &request,
                                                                            std::string *errorMessage) const
{
    ShapeMatcherEngine::MatchParams params;
    params.minScore = request.minScore;
    params.maxMatches = request.maxMatches;
    params.maxOverlap = request.maxOverlap;
    params.coarseStride = request.coarseStride;
    params.coarseCandidateLimit = 420;
    params.subpixel = request.subpixel;
    params.timeoutMs = 15000;

    const std::vector<ShapeMatcherEngine::Match> engineMatches = m_engine.match(image, params, errorMessage);
    std::vector<TemplateMatchResult> results;
    results.reserve(engineMatches.size());
    for (const ShapeMatcherEngine::Match &match : engineMatches) {
        TemplateMatchResult result;
        result.center = match.center;
        result.angleDeg = match.angleDeg;
        result.score = match.score;
        result.matchedPoints = match.matchedPoints;
        result.elapsedMs = match.elapsedMs;
        result.corners = match.corners;
        results.push_back(result);
    }
    return results;
}

std::unique_ptr<TemplateMatchingAlgorithm> createDefaultTemplateMatchingAlgorithm()
{
    return std::make_unique<ShapeBasedTemplateMatchingAlgorithm>();
}
