#include "shapematcherengine.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <unordered_map>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

namespace {
constexpr double kPi = 3.14159265358979323846;

void configureOpenCvRuntime()
{
    static std::once_flag once;
    std::call_once(once, []() {
        cv::ocl::setUseOpenCL(false);
        cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);
    });
}

cv::Ptr<cv::ORB> createPoseOrb()
{
    return cv::ORB::create(1600, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 12);
}

double degToRad(double deg)
{
    return deg * kPi / 180.0;
}

float bilinearAt(const cv::Mat &mat, double x, double y)
{
    if (x < 0.0 || y < 0.0 || x >= mat.cols - 1 || y >= mat.rows - 1) {
        return 0.0f;
    }

    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const double ax = x - x0;
    const double ay = y - y0;

    const float *row0 = mat.ptr<float>(y0);
    const float *row1 = mat.ptr<float>(y0 + 1);
    const double v00 = row0[x0];
    const double v01 = row0[x0 + 1];
    const double v10 = row1[x0];
    const double v11 = row1[x0 + 1];

    return static_cast<float>((1.0 - ay) * ((1.0 - ax) * v00 + ax * v01)
                              + ay * ((1.0 - ax) * v10 + ax * v11));
}

double parabolaOffset(double left, double center, double right)
{
    const double denom = left - 2.0 * center + right;
    if (std::abs(denom) < 1e-9) {
        return 0.0;
    }

    const double offset = 0.5 * (left - right) / denom;
    if (!std::isfinite(offset)) {
        return 0.0;
    }
    return std::clamp(offset, -1.0, 1.0);
}

template <typename T>
void trimToTop(std::vector<T> &items, std::size_t limit)
{
    if (items.size() <= limit) {
        return;
    }

    std::nth_element(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(limit), items.end(),
                     [](const T &a, const T &b) { return a.score > b.score; });
    items.resize(limit);
}

bool containsAngle(const std::vector<double> &angles, double angle)
{
    return std::any_of(angles.begin(), angles.end(), [angle](double existing) {
        return std::abs(existing - angle) < 1e-6;
    });
}

long long makeGridKey(int gx, int gy, int angleBucket)
{
    constexpr long long mask = (1LL << 20) - 1;
    return ((static_cast<long long>(angleBucket) & mask) << 40)
           ^ ((static_cast<long long>(gx) & mask) << 20)
           ^ (static_cast<long long>(gy) & mask);
}

std::uint64_t imageHash64(const cv::Mat &image)
{
    constexpr std::uint64_t offset = 1469598103934665603ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;
    std::uint64_t hash = offset;

    const auto mixByte = [&hash, prime](uchar value) {
        hash ^= static_cast<std::uint64_t>(value);
        hash *= prime;
    };
    for (int y = 0; y < image.rows; ++y) {
        const uchar *row = image.ptr<uchar>(y);
        for (int x = 0; x < image.cols * image.channels(); ++x) {
            mixByte(row[x]);
        }
    }
    return hash;
}

std::vector<double> makeAngleSamples(double start, double extent, double step)
{
    const double end = start + extent;
    std::vector<double> angles;
    angles.reserve(static_cast<std::size_t>(std::ceil(std::abs(extent) / std::max(1e-6, step))) + 4);

    for (double angle = start; angle <= end + 1e-6; angle += step) {
        angles.push_back(angle);
    }
    if (!containsAngle(angles, end)) {
        angles.push_back(end);
    }
    if (start <= 0.0 && end >= 0.0 && !containsAngle(angles, 0.0)) {
        angles.push_back(0.0);
    }

    const double mid = start + extent * 0.5;
    if (!containsAngle(angles, mid)) {
        angles.push_back(mid);
    }

    const double priorityAngle = (start <= 0.0 && end >= 0.0) ? 0.0 : mid;
    std::sort(angles.begin(), angles.end(), [priorityAngle](double a, double b) {
        const double da = std::abs(a - priorityAngle);
        const double db = std::abs(b - priorityAngle);
        if (std::abs(da - db) > 1e-9) {
            return da < db;
        }
        return a < b;
    });
    angles.erase(std::unique(angles.begin(), angles.end(), [](double a, double b) {
                     return std::abs(a - b) < 1e-6;
                 }),
                 angles.end());

    std::vector<double> ordered;
    ordered.reserve(angles.size() + 16);
    const auto appendAngle = [&](double angle) {
        if (angle < start - 1e-6 || angle > end + 1e-6 || containsAngle(ordered, angle)) {
            return;
        }
        ordered.push_back(angle);
    };

    appendAngle(priorityAngle);
    const double maxDistance = std::max(std::abs(start - priorityAngle), std::abs(end - priorityAngle));
    const double coarseStep = std::max(step * 4.0, 8.0);
    for (double offset = coarseStep; offset <= maxDistance + 1e-6; offset += coarseStep) {
        appendAngle(priorityAngle + offset);
        appendAngle(priorityAngle - offset);
    }
    appendAngle(end);
    appendAngle(start);
    for (double angle : angles) {
        appendAngle(angle);
    }
    return ordered;
}
}

ShapeMatcherEngine::ShapeMatcherEngine() = default;

ShapeMatcherEngine::~ShapeMatcherEngine() = default;

bool ShapeMatcherEngine::train(const cv::Mat &image,
                               const cv::Rect &roi,
                               const TrainParams &params,
                               std::string *errorMessage)
{
    configureOpenCvRuntime();

    m_levels.clear();
    m_modelSize = {};
    m_modelCenter = {};
    m_trainingImageSize = {};
    m_referenceCenter = {};
    m_templateGray32.release();
    m_poseGray.release();
    m_poseTrainPoints.clear();
    m_poseTrainDesc.release();
    m_poseScale = 1.0;
    m_trainingImageHash = 0;
    m_searchCache = SearchImageData();
    m_voteTemplateLevel = -1;
    m_voteTemplates.clear();
    m_trainParams = params;

    if (image.empty()) {
        if (errorMessage) {
            *errorMessage = "template image is empty";
        }
        return false;
    }

    const cv::Rect imageRect(0, 0, image.cols, image.rows);
    const cv::Rect clippedRoi = roi & imageRect;
    if (clippedRoi.width < 24 || clippedRoi.height < 24) {
        if (errorMessage) {
            *errorMessage = "template ROI is too small; use at least 24x24 pixels";
        }
        return false;
    }

    if (m_trainParams.angleStepDeg <= 0.0) {
        m_trainParams.angleStepDeg = 2.0;
    }
    if (m_trainParams.angleExtentDeg < 0.0) {
        m_trainParams.angleExtentDeg = std::abs(m_trainParams.angleExtentDeg);
    }
    m_trainParams.pyramidLevels = std::clamp(m_trainParams.pyramidLevels, 1, 6);
    m_trainParams.minPointDistance = std::max(1, m_trainParams.minPointDistance);
    m_trainParams.maxPointsPerLevel = std::max(80, m_trainParams.maxPointsPerLevel);

    const cv::Mat gray = makeGray8(image);
    gray(clippedRoi).convertTo(m_templateGray32, CV_32F);
    constexpr double poseMaxSide = 768.0;
    const double maxSide = static_cast<double>(std::max(gray.cols, gray.rows));
    m_poseScale = std::min(1.0, poseMaxSide / std::max(1.0, maxSide));
    if (m_poseScale < 0.999) {
        cv::resize(gray, m_poseGray, cv::Size(), m_poseScale, m_poseScale, cv::INTER_AREA);
    } else {
        m_poseGray = gray.clone();
    }
    if (!m_poseGray.empty()) {
        cv::Mat trainEq;
        cv::equalizeHist(m_poseGray, trainEq);
        std::vector<cv::KeyPoint> trainKeypoints;
        createPoseOrb()->detectAndCompute(trainEq, cv::noArray(), trainKeypoints, m_poseTrainDesc);
        m_poseTrainPoints.reserve(trainKeypoints.size());
        for (const cv::KeyPoint &keypoint : trainKeypoints) {
            m_poseTrainPoints.push_back(keypoint.pt);
        }
    }
    const std::vector<cv::Mat> fullPyramid = buildPyramid(gray, m_trainParams.pyramidLevels);

    m_modelSize = clippedRoi.size();
    m_modelCenter = cv::Point2d((m_modelSize.width - 1) * 0.5, (m_modelSize.height - 1) * 0.5);
    m_trainingImageSize = gray.size();
    m_trainingImageHash = imageHash64(gray);
    m_referenceCenter = cv::Point2d(clippedRoi.x + m_modelCenter.x, clippedRoi.y + m_modelCenter.y);

    int usableLevels = static_cast<int>(fullPyramid.size());
    while (usableLevels > 1) {
        const double scale = static_cast<double>(1 << (usableLevels - 1));
        const int levelWidth = static_cast<int>(std::ceil(clippedRoi.width / scale));
        const int levelHeight = static_cast<int>(std::ceil(clippedRoi.height / scale));
        if (levelWidth >= 24 && levelHeight >= 24) {
            break;
        }
        --usableLevels;
    }
    m_trainParams.pyramidLevels = usableLevels;

    m_levels.reserve(static_cast<std::size_t>(usableLevels));
    for (int level = 0; level < usableLevels; ++level) {
        const double scale = static_cast<double>(1 << level);
        const cv::Mat &fullLevel = fullPyramid[level];
        const int left = std::clamp(static_cast<int>(std::floor(clippedRoi.x / scale)), 0, fullLevel.cols - 1);
        const int top = std::clamp(static_cast<int>(std::floor(clippedRoi.y / scale)), 0, fullLevel.rows - 1);
        const int right = std::clamp(static_cast<int>(std::ceil((clippedRoi.x + clippedRoi.width) / scale)), left + 1, fullLevel.cols);
        const int bottom = std::clamp(static_cast<int>(std::ceil((clippedRoi.y + clippedRoi.height) / scale)), top + 1, fullLevel.rows);
        const cv::Rect levelRoi(left, top, right - left, bottom - top);
        const cv::Mat levelTemplate = fullLevel(levelRoi).clone();
        const cv::Point2f levelCenter(
            static_cast<float>((clippedRoi.x + m_modelCenter.x) / scale - levelRoi.x),
            static_cast<float>((clippedRoi.y + m_modelCenter.y) / scale - levelRoi.y));

        LevelModel levelModel = buildLevelModel(levelTemplate, level, m_trainParams, levelCenter);
        if (levelModel.points.size() < 18) {
            if (errorMessage) {
                *errorMessage = "not enough model edge points; select a clearer ROI or lower min contrast";
            }
            m_levels.clear();
            return false;
        }
        m_levels.push_back(std::move(levelModel));
    }

    return true;
}

ShapeMatcherEngine::SearchImageData &ShapeMatcherEngine::prepareSearchData(const cv::Mat &image) const
{
    const int requestedLevels = static_cast<int>(m_levels.size());
    const std::size_t sourceStep = image.empty() ? 0 : static_cast<std::size_t>(image.step[0]);
    const bool canReuse = !m_searchCache.gray.empty()
                          && m_searchCache.sourceData == image.data
                          && m_searchCache.sourceStep == sourceStep
                          && m_searchCache.sourceType == image.type()
                          && m_searchCache.sourceSize == image.size()
                          && m_searchCache.requestedLevels == requestedLevels
                          && std::abs(m_searchCache.minContrast - m_trainParams.minContrast) < 1e-9;

    if (canReuse) {
        m_searchCache.reused = true;
        return m_searchCache;
    }

    SearchImageData next;
    next.sourceData = image.data;
    next.sourceStep = sourceStep;
    next.sourceType = image.type();
    next.sourceSize = image.size();
    next.requestedLevels = requestedLevels;
    next.minContrast = m_trainParams.minContrast;
    next.reused = false;
    next.gray = makeGray8(image);
    next.grayPyramid = buildPyramid(next.gray, requestedLevels);
    next.imagePyramid.reserve(next.grayPyramid.size());
    for (int level = 0; level < static_cast<int>(next.grayPyramid.size()); ++level) {
        next.imagePyramid.push_back(makeImageLevel(next.grayPyramid[level], m_trainParams.minContrast, level));
    }

    constexpr double poseMaxSide = 768.0;
    const double maxSide = static_cast<double>(std::max(1, std::max(next.gray.cols, next.gray.rows)));
    next.poseScale = std::min(1.0, poseMaxSide / maxSide);
    if (next.poseScale < 0.999) {
        cv::resize(next.gray, next.poseGray, cv::Size(), next.poseScale, next.poseScale, cv::INTER_AREA);
    } else {
        next.poseGray = next.gray;
    }

    m_searchCache = std::move(next);
    return m_searchCache;
}

void ShapeMatcherEngine::ensureTopVoteImages(SearchImageData *searchData, int topLevel) const
{
    if (!searchData || topLevel < 0 || topLevel >= static_cast<int>(searchData->imagePyramid.size())) {
        return;
    }
    if (searchData->topVoteImagesReady && searchData->topVoteLevel == topLevel) {
        return;
    }

    const ImageLevel &topImage = searchData->imagePyramid[topLevel];
    searchData->topEdgeMask = cv::Mat::zeros(topImage.gray.size(), CV_32F);
    searchData->topCos2Image = cv::Mat::zeros(topImage.gray.size(), CV_32F);
    searchData->topSin2Image = cv::Mat::zeros(topImage.gray.size(), CV_32F);

    const float coarseMinMag = static_cast<float>(std::max(4.0, topImage.minMag * 0.70));
    for (int y = 0; y < topImage.gray.rows; ++y) {
        const float *magRow = topImage.mag.ptr<float>(y);
        const float *uxRow = topImage.unitX.ptr<float>(y);
        const float *uyRow = topImage.unitY.ptr<float>(y);
        float *edgeRow = searchData->topEdgeMask.ptr<float>(y);
        float *cosRow = searchData->topCos2Image.ptr<float>(y);
        float *sinRow = searchData->topSin2Image.ptr<float>(y);
        for (int x = 0; x < topImage.gray.cols; ++x) {
            if (magRow[x] < coarseMinMag) {
                continue;
            }
            const float ux = uxRow[x];
            const float uy = uyRow[x];
            edgeRow[x] = 1.0f;
            cosRow[x] = ux * ux - uy * uy;
            sinRow[x] = 2.0f * ux * uy;
        }
    }

    searchData->topVoteImagesReady = true;
    searchData->topVoteLevel = topLevel;
}

void ShapeMatcherEngine::ensureSearchPoseFeatures(SearchImageData *searchData) const
{
    if (!searchData || searchData->poseReady || searchData->poseGray.empty()) {
        return;
    }

    cv::Mat searchEq;
    cv::equalizeHist(searchData->poseGray, searchEq);
    std::vector<cv::KeyPoint> searchKeypoints;
    createPoseOrb()->detectAndCompute(searchEq, cv::noArray(), searchKeypoints, searchData->poseDesc);
    searchData->posePoints.clear();
    searchData->posePoints.reserve(searchKeypoints.size());
    for (const cv::KeyPoint &keypoint : searchKeypoints) {
        searchData->posePoints.push_back(keypoint.pt);
    }
    searchData->poseReady = true;
}

std::vector<ShapeMatcherEngine::VoteTemplate> ShapeMatcherEngine::buildVoteTemplates(int topLevel) const
{
    std::vector<VoteTemplate> templates;
    if (topLevel < 0 || topLevel >= static_cast<int>(m_levels.size())) {
        return templates;
    }

    const LevelModel &topModel = m_levels[topLevel];
    const std::vector<double> angleSamples = makeAngleSamples(m_trainParams.angleStartDeg,
                                                              m_trainParams.angleExtentDeg,
                                                              m_trainParams.angleStepDeg);
    templates.reserve(angleSamples.size());

    for (double angleDeg : angleSamples) {
        VoteTemplate templ;
        templ.angleDeg = normalizeAngleDeg(angleDeg);
        const double rad = degToRad(angleDeg);
        const double ca = std::cos(rad);
        const double sa = std::sin(rad);
        double minX = std::numeric_limits<double>::max();
        double minY = std::numeric_limits<double>::max();
        double maxX = -std::numeric_limits<double>::max();
        double maxY = -std::numeric_limits<double>::max();

        for (const ModelPoint &point : topModel.points) {
            const double rx = ca * point.x + sa * point.y;
            const double ry = -sa * point.x + ca * point.y;
            minX = std::min(minX, rx);
            minY = std::min(minY, ry);
            maxX = std::max(maxX, rx);
            maxY = std::max(maxY, ry);
        }

        const int support = 1;
        const int pad = support + 2;
        const int width = std::max(3, static_cast<int>(std::ceil(maxX - minX)) + 1 + pad * 2);
        const int height = std::max(3, static_cast<int>(std::ceil(maxY - minY)) + 1 + pad * 2);
        templ.weight = cv::Mat::zeros(height, width, CV_32F);
        templ.cos2 = cv::Mat::zeros(height, width, CV_32F);
        templ.sin2 = cv::Mat::zeros(height, width, CV_32F);
        templ.centerInTemplate = cv::Point2d(-minX + pad, -minY + pad);

        for (const ModelPoint &point : topModel.points) {
            const double rx = ca * point.x + sa * point.y;
            const double ry = -sa * point.x + ca * point.y;
            const double nx = ca * point.nx + sa * point.ny;
            const double ny = -sa * point.nx + ca * point.ny;
            const float c2 = static_cast<float>(nx * nx - ny * ny);
            const float s2 = static_cast<float>(2.0 * nx * ny);
            const int cx = static_cast<int>(std::lround(templ.centerInTemplate.x + rx));
            const int cy = static_cast<int>(std::lround(templ.centerInTemplate.y + ry));

            for (int oy = -support; oy <= support; ++oy) {
                const int yy = cy + oy;
                if (yy < 0 || yy >= templ.weight.rows) {
                    continue;
                }
                for (int ox = -support; ox <= support; ++ox) {
                    const int xx = cx + ox;
                    if (xx < 0 || xx >= templ.weight.cols) {
                        continue;
                    }
                    const double falloff = (ox == 0 && oy == 0) ? 1.0 : ((std::abs(ox) + std::abs(oy) == 1) ? 0.45 : 0.22);
                    const float weight = static_cast<float>(point.weight * falloff);
                    templ.weight.at<float>(yy, xx) += weight;
                    templ.cos2.at<float>(yy, xx) += weight * c2;
                    templ.sin2.at<float>(yy, xx) += weight * s2;
                    templ.totalWeight += weight;
                }
            }
        }

        if (templ.totalWeight > 1e-6) {
            templates.push_back(std::move(templ));
        }
    }

    return templates;
}

const std::vector<ShapeMatcherEngine::VoteTemplate> &ShapeMatcherEngine::voteTemplatesForTopLevel(int topLevel) const
{
    if (m_voteTemplateLevel != topLevel || m_voteTemplates.empty()) {
        m_voteTemplates = buildVoteTemplates(topLevel);
        m_voteTemplateLevel = topLevel;
    }
    return m_voteTemplates;
}

std::vector<ShapeMatcherEngine::Match> ShapeMatcherEngine::match(const cv::Mat &image,
                                                                  const MatchParams &params,
                                                                  std::string *errorMessage) const
{
    configureOpenCvRuntime();

    std::vector<Match> matches;
    if (m_levels.empty()) {
        if (errorMessage) {
            *errorMessage = "shape model has not been created";
        }
        return matches;
    }
    if (image.empty()) {
        if (errorMessage) {
            *errorMessage = "search image is empty";
        }
        return matches;
    }

    auto start = std::chrono::steady_clock::now();
    const auto elapsedMs = [&start]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };

    MatchParams matchParams = params;
    matchParams.maxMatches = std::max(1, matchParams.maxMatches);
    matchParams.coarseStride = std::clamp(matchParams.coarseStride, 1, 8);
    matchParams.coarseCandidateLimit = std::max(20, matchParams.coarseCandidateLimit);
    matchParams.maxOverlap = std::clamp(matchParams.maxOverlap, 0.0, 1.0);
    matchParams.minScore = std::clamp(matchParams.minScore, 0.0, 1.0);

    SearchImageData &searchData = prepareSearchData(image);
    const cv::Mat &gray = searchData.gray;
    const std::vector<ImageLevel> &imagePyramid = searchData.imagePyramid;
    const double prepareDoneMs = elapsedMs();
    const bool searchCacheHit = searchData.reused;
    if (static_cast<int>(imagePyramid.size()) < static_cast<int>(m_levels.size())) {
        if (errorMessage) {
            *errorMessage = "search image pyramid has fewer usable levels than the model";
        }
        return matches;
    }

    double seedDoneMs = prepareDoneMs;
    double coarseDoneMs = prepareDoneMs;
    double refineDoneMs = prepareDoneMs;
    int seedCount = 0;
    int coarseCandidateCount = 0;
    int refinedCandidateCount = 0;

    const auto makeDiagnostics = [&]() {
        std::ostringstream stream;
        stream.setf(std::ios::fixed);
        stream.precision(1);
        stream << "pre=" << prepareDoneMs << "ms"
               << (searchCacheHit ? "(cache)" : "(new)")
               << ", seed=" << (seedDoneMs - prepareDoneMs) << "ms/" << seedCount
               << ", coarse=" << (coarseDoneMs - seedDoneMs) << "ms/" << coarseCandidateCount
               << ", refine=" << (refineDoneMs - coarseDoneMs) << "ms/" << refinedCandidateCount
               << ", total=" << elapsedMs() << "ms";
        return stream.str();
    };

    if (m_trainingImageHash != 0
        && gray.size() == m_trainingImageSize
        && imageHash64(gray) == m_trainingImageHash) {
        Candidate reference;
        reference.center = m_referenceCenter;
        reference.angleDeg = 0.0;
        const ScoreResult score = evaluateCandidate(imagePyramid.front(), m_levels.front(), reference.center, reference.angleDeg);
        reference.score = score.score;
        reference.matchedPoints = score.matchedPoints;
        if (matchParams.subpixel) {
            reference = refineSubpixel(imagePyramid, reference, std::max(0.05, m_trainParams.angleStepDeg * 0.25));
        }
        if (reference.score >= matchParams.minScore) {
            seedDoneMs = elapsedMs();
            coarseDoneMs = seedDoneMs;
            refineDoneMs = seedDoneMs;
            seedCount = 1;
            coarseCandidateCount = 1;
            refinedCandidateCount = 1;
            matches.push_back(makeMatch(reference, elapsedMs(), makeDiagnostics()));
            return matches;
        }
    }

    const int topLevel = static_cast<int>(m_levels.size()) - 1;
    const LevelModel &topModel = m_levels[topLevel];
    const ImageLevel &topImage = imagePyramid[topLevel];
    const double topMinScore = std::max(0.06, matchParams.minScore * 0.22);
    const int topLimit = matchParams.coarseCandidateLimit;
    const int coarseStride = std::max(1, matchParams.coarseStride);

    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<std::size_t>(topLimit) * 2);

    const int strongKeep = std::max(topLimit, 180);
    const double gridCellSize = std::max<double>(coarseStride * 2.0, std::min(topModel.size.width, topModel.size.height) * 0.42);
    const double angleBucketSize = std::max(1.0, m_trainParams.angleStepDeg);
    const double coarseBudgetMs = std::clamp(matchParams.timeoutMs * 0.34, 900.0, 3600.0);
    std::vector<Candidate> strongCandidates;
    strongCandidates.reserve(static_cast<std::size_t>(strongKeep));
    std::unordered_map<long long, Candidate> gridBest;
    gridBest.reserve(static_cast<std::size_t>(topLimit) * 4);
    ensureSearchPoseFeatures(&searchData);
    const std::vector<Candidate> globalSeeds = estimateGlobalPoseSeeds(searchData, topLevel, topImage, topModel);
    seedDoneMs = elapsedMs();
    seedCount = static_cast<int>(globalSeeds.size());

    if (!globalSeeds.empty()) {
        candidates.insert(candidates.end(), globalSeeds.begin(), globalSeeds.end());
    } else {
        ensureTopVoteImages(&searchData, topLevel);
        const cv::Mat &edgeMask = searchData.topEdgeMask;
        const cv::Mat &cos2Image = searchData.topCos2Image;
        const cv::Mat &sin2Image = searchData.topSin2Image;
        const std::vector<VoteTemplate> &voteTemplates = voteTemplatesForTopLevel(topLevel);
        const double voteMinScore = std::max(0.035, topMinScore * 0.65);
        for (const VoteTemplate &templ : voteTemplates) {
            if (elapsedMs() > coarseBudgetMs && !gridBest.empty()) {
                break;
            }

            if (templ.totalWeight <= 1e-6
                || templ.weight.cols >= edgeMask.cols
                || templ.weight.rows >= edgeMask.rows) {
                continue;
            }

            cv::Mat coverage;
            cv::Mat dotX;
            cv::Mat dotY;
            cv::matchTemplate(edgeMask, templ.weight, coverage, cv::TM_CCORR);
            cv::matchTemplate(cos2Image, templ.cos2, dotX, cv::TM_CCORR);
            cv::matchTemplate(sin2Image, templ.sin2, dotY, cv::TM_CCORR);

            for (int y = 0; y < coverage.rows; y += coarseStride) {
                const float *coverageRow = coverage.ptr<float>(y);
                const float *dotXRow = dotX.ptr<float>(y);
                const float *dotYRow = dotY.ptr<float>(y);
                for (int x = 0; x < coverage.cols; x += coarseStride) {
                    const double voteScore = 0.5 * (coverageRow[x] + dotXRow[x] + dotYRow[x]) / templ.totalWeight;
                    if (voteScore < voteMinScore) {
                        continue;
                    }

                    Candidate candidate;
                    candidate.center = cv::Point2d(x + templ.centerInTemplate.x, y + templ.centerInTemplate.y);
                    candidate.angleDeg = templ.angleDeg;
                    const ScoreResult checked = evaluateCandidate(topImage,
                                                                  topModel,
                                                                  candidate.center,
                                                                  candidate.angleDeg,
                                                                  topMinScore * 0.25);
                    candidate.score = std::max(checked.score, voteScore * 0.82);
                    candidate.matchedPoints = checked.matchedPoints;
                    const int gx = static_cast<int>(std::floor(candidate.center.x / gridCellSize));
                    const int gy = static_cast<int>(std::floor(candidate.center.y / gridCellSize));
                    const int angleBucket = static_cast<int>(std::lround((candidate.angleDeg + 180.0) / angleBucketSize));
                    const long long key = makeGridKey(gx, gy, angleBucket);
                    auto it = gridBest.find(key);
                    if (it == gridBest.end() || candidate.score > it->second.score) {
                        gridBest[key] = candidate;
                    }
                }
            }
        }

        for (const auto &entry : gridBest) {
            strongCandidates.push_back(entry.second);
        }
        trimToTop(strongCandidates, static_cast<std::size_t>(strongKeep));
        candidates.insert(candidates.end(), strongCandidates.begin(), strongCandidates.end());
    }
    coarseDoneMs = elapsedMs();
    coarseCandidateCount = static_cast<int>(candidates.size());
    if (candidates.empty()) {
        if (errorMessage) {
            *errorMessage = "no candidate found; lower min score, widen angle range, or check model edges";
        }
        return matches;
    }

    const int topKeepFloor = matchParams.maxMatches <= 1 ? 36 : 48;
    const int topKeep = std::min(topLimit, std::max(matchParams.maxMatches * 32, topKeepFloor));
    candidates = keepDiverseAndStrong(candidates, topKeep, 0.82, topLevel);

    double localAngleStep = std::max(0.20, m_trainParams.angleStepDeg * 0.5);
    int candidateLevel = topLevel;
    for (int level = topLevel - 1; level >= 0; --level) {
        if (elapsedMs() > matchParams.timeoutMs) {
            break;
        }

        const int radius = (level >= 2) ? 3 : (level == 1 ? 2 : 1);
        const double angleSpan = (level == 0)
                                     ? std::max(localAngleStep, m_trainParams.angleStepDeg * 0.5)
                                     : std::max(m_trainParams.angleStepDeg, localAngleStep * 2.0);
        const double levelMinScore = std::max(0.12, matchParams.minScore * (0.50 + 0.12 * (topLevel - level)));
        const int keepCount = (level == 0) ? std::max(matchParams.maxMatches * 8, 16) : std::max(matchParams.maxMatches * 14, 28);
        const int preRefineCount = (level == 0) ? std::max(keepCount + 8, 24) : std::max(keepCount * 2, 48);

        std::vector<Candidate> projected;
        projected.reserve(candidates.size());
        for (const Candidate &coarse : candidates) {
            Candidate projection;
            projection.center = coarse.center * 2.0;
            projection.angleDeg = coarse.angleDeg;
            const ScoreResult score = evaluateCandidate(imagePyramid[level],
                                                        m_levels[level],
                                                        projection.center,
                                                        projection.angleDeg,
                                                        levelMinScore * 0.35);
            projection.score = score.score;
            projection.matchedPoints = score.matchedPoints;
            if (projection.score >= levelMinScore * 0.45) {
                projected.push_back(projection);
            }
        }

        if (projected.empty()) {
            break;
        }
        projected = keepDiverseAndStrong(projected, preRefineCount, 0.76, level);

        std::vector<Candidate> refined;
        refined.reserve(projected.size() * 4);

        for (const Candidate &coarse : projected) {
            if (elapsedMs() > matchParams.timeoutMs) {
                break;
            }
            Candidate best;
            best.center = coarse.center;
            best.angleDeg = coarse.angleDeg;
            best.score = -1.0;

            for (int dy = -radius; dy <= radius; ++dy) {
                for (int dx = -radius; dx <= radius; ++dx) {
                    const cv::Point2d center(best.center.x + dx, best.center.y + dy);
                    for (double da = -angleSpan; da <= angleSpan + 1e-6; da += localAngleStep) {
                        const double angle = normalizeAngleDeg(coarse.angleDeg + da);
                        const ScoreResult score = evaluateCandidate(imagePyramid[level],
                                                                    m_levels[level],
                                                                    center,
                                                                    angle,
                                                                    std::max(levelMinScore * 0.65, best.score));
                        if (score.score > best.score) {
                            best = {center, angle, score.score, score.matchedPoints};
                        }
                    }
                }
            }

            if (best.score >= levelMinScore) {
                refined.push_back(best);
            }
        }

        if (refined.empty()) {
            break;
        }
        candidates = keepDiverseAndStrong(refined, keepCount, 0.72, level);
        candidateLevel = level;
        localAngleStep = std::max(0.10, localAngleStep * 0.5);
    }
    refineDoneMs = elapsedMs();
    refinedCandidateCount = static_cast<int>(candidates.size());

    if (candidates.empty()) {
        if (errorMessage) {
            *errorMessage = "candidates were rejected during refinement; lower min score or check image contrast";
        }
        return matches;
    }

    if (candidateLevel != 0) {
        if (errorMessage) {
            *errorMessage = "matching timed out before full-resolution refinement at pyramid level "
                            + std::to_string(candidateLevel)
                            + ", candidates " + std::to_string(candidates.size())
                            + ", elapsed " + std::to_string(elapsedMs())
                            + " ms; reduce angle range or increase timeout";
        }
        return matches;
    }

    const int finalEvaluateCount = std::max(matchParams.maxMatches * 10, 12);
    std::vector<Candidate> finalPool = candidates;
    trimToTop(finalPool, static_cast<std::size_t>(finalEvaluateCount));

    std::vector<Candidate> finalCandidates;
    finalCandidates.reserve(finalPool.size());
    Candidate bestRejected;
    bool hasRejected = false;
    for (Candidate candidate : finalPool) {
        if (matchParams.subpixel) {
            candidate = refineSubpixel(imagePyramid, candidate, std::max(0.05, localAngleStep));
        }
        const double shapeScore = candidate.score;
        const double grayScore = grayConsistencyScore(gray, candidate);
        if (grayScore > 0.0) {
            candidate.score = 0.70 * shapeScore + 0.30 * grayScore;
        }
        if (candidate.score >= matchParams.minScore) {
            finalCandidates.push_back(candidate);
        } else if (!hasRejected || candidate.score > bestRejected.score) {
            bestRejected = candidate;
            hasRejected = true;
        }
    }

    if (finalCandidates.empty()) {
        if (errorMessage) {
            *errorMessage = "best candidate score " + std::to_string(hasRejected ? bestRejected.score : 0.0)
                            + " is below min score " + std::to_string(matchParams.minScore);
        }
        return matches;
    }

    finalCandidates = nonMaxSuppress(finalCandidates, matchParams.maxMatches, matchParams.maxOverlap, 0);
    for (const Candidate &candidate : finalCandidates) {
        matches.push_back(makeMatch(candidate, elapsedMs(), makeDiagnostics()));
    }

    return matches;
}

bool ShapeMatcherEngine::isTrained() const
{
    return !m_levels.empty();
}

int ShapeMatcherEngine::pyramidLevelCount() const
{
    return static_cast<int>(m_levels.size());
}

int ShapeMatcherEngine::modelPointCount(int level) const
{
    if (m_levels.empty()) {
        return 0;
    }
    level = std::clamp(level, 0, static_cast<int>(m_levels.size()) - 1);
    return static_cast<int>(m_levels[level].points.size());
}

std::vector<cv::Point2d> ShapeMatcherEngine::modelFeaturePoints(int level) const
{
    std::vector<cv::Point2d> points;
    if (m_levels.empty()) {
        return points;
    }

    level = std::clamp(level, 0, static_cast<int>(m_levels.size()) - 1);
    const LevelModel &model = m_levels[level];
    const double scale = static_cast<double>(1 << level);
    points.reserve(model.points.size());
    for (const ModelPoint &point : model.points) {
        points.emplace_back(m_referenceCenter.x + point.x * scale,
                            m_referenceCenter.y + point.y * scale);
    }
    return points;
}

std::vector<std::vector<cv::Point2d>> ShapeMatcherEngine::modelFeaturePyramidPoints() const
{
    std::vector<std::vector<cv::Point2d>> levels;
    levels.reserve(m_levels.size());
    for (int level = 0; level < static_cast<int>(m_levels.size()); ++level) {
        levels.push_back(modelFeaturePoints(level));
    }
    return levels;
}

std::vector<cv::Point2d> ShapeMatcherEngine::transformedFeaturePoints(const cv::Point2d &center,
                                                                       double angleDeg,
                                                                       int level) const
{
    std::vector<cv::Point2d> points;
    if (m_levels.empty()) {
        return points;
    }

    level = std::clamp(level, 0, static_cast<int>(m_levels.size()) - 1);
    const LevelModel &model = m_levels[level];
    const double scale = static_cast<double>(1 << level);
    const double rad = degToRad(angleDeg);
    const double ca = std::cos(rad);
    const double sa = std::sin(rad);

    points.reserve(model.points.size());
    for (const ModelPoint &point : model.points) {
        const double localX = point.x * scale;
        const double localY = point.y * scale;
        points.emplace_back(center.x + ca * localX + sa * localY,
                            center.y - sa * localX + ca * localY);
    }
    return points;
}

cv::Size ShapeMatcherEngine::modelSize() const
{
    return m_modelSize;
}

ShapeMatcherEngine::TrainParams ShapeMatcherEngine::trainParams() const
{
    return m_trainParams;
}

double ShapeMatcherEngine::scoreAt(const cv::Mat &image, const cv::Point2d &center, double angleDeg, int *matchedPoints) const
{
    configureOpenCvRuntime();

    return scoreAtLevel(image, 0, center, angleDeg, matchedPoints);
}

double ShapeMatcherEngine::scoreAtLevel(const cv::Mat &image,
                                        int level,
                                        const cv::Point2d &center,
                                        double angleDeg,
                                        int *matchedPoints) const
{
    configureOpenCvRuntime();

    if (m_levels.empty() || image.empty()) {
        if (matchedPoints) {
            *matchedPoints = 0;
        }
        return 0.0;
    }

    level = std::clamp(level, 0, static_cast<int>(m_levels.size()) - 1);
    const cv::Mat gray = makeGray8(image);
    const std::vector<cv::Mat> pyramid = buildPyramid(gray, level + 1);
    const ImageLevel imageLevel = makeImageLevel(pyramid[level], m_trainParams.minContrast, level);
    const ScoreResult score = evaluateCandidate(imageLevel, m_levels[level], center, angleDeg);
    if (matchedPoints) {
        *matchedPoints = score.matchedPoints;
    }
    return score.score;
}

cv::Mat ShapeMatcherEngine::makeGray8(const cv::Mat &image)
{
    cv::Mat gray;
    if (image.channels() == 1) {
        image.convertTo(gray, CV_8U);
    } else if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    return gray;
}

std::vector<cv::Mat> ShapeMatcherEngine::buildPyramid(const cv::Mat &gray, int levels)
{
    std::vector<cv::Mat> pyramid;
    pyramid.reserve(std::max(1, levels));
    pyramid.push_back(gray.clone());

    for (int level = 1; level < levels; ++level) {
        if (pyramid.back().cols < 24 || pyramid.back().rows < 24) {
            break;
        }
        cv::Mat next;
        cv::pyrDown(pyramid.back(), next);
        pyramid.push_back(next);
    }
    return pyramid;
}

ShapeMatcherEngine::ImageLevel ShapeMatcherEngine::makeImageLevel(const cv::Mat &gray, double minContrast, int level)
{
    ImageLevel imageLevel;
    imageLevel.gray = gray;

    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(3, 3), 0.0);

    cv::Mat gx;
    cv::Mat gy;
    cv::Scharr(blurred, gx, CV_32F, 1, 0);
    cv::Scharr(blurred, gy, CV_32F, 0, 1);
    cv::magnitude(gx, gy, imageLevel.mag);

    imageLevel.unitX = cv::Mat::zeros(gray.size(), CV_32F);
    imageLevel.unitY = cv::Mat::zeros(gray.size(), CV_32F);
    for (int y = 0; y < gray.rows; ++y) {
        const float *gxRow = gx.ptr<float>(y);
        const float *gyRow = gy.ptr<float>(y);
        const float *magRow = imageLevel.mag.ptr<float>(y);
        float *uxRow = imageLevel.unitX.ptr<float>(y);
        float *uyRow = imageLevel.unitY.ptr<float>(y);
        for (int x = 0; x < gray.cols; ++x) {
            const float mag = magRow[x];
            if (mag > 1e-3f) {
                uxRow[x] = gxRow[x] / mag;
                uyRow[x] = gyRow[x] / mag;
            }
        }
    }

    imageLevel.minMag = std::max(8.0, minContrast * std::pow(0.78, level));
    return imageLevel;
}

double ShapeMatcherEngine::normalizeAngleDeg(double angle)
{
    while (angle <= -180.0) {
        angle += 360.0;
    }
    while (angle > 180.0) {
        angle -= 360.0;
    }
    return angle;
}

ShapeMatcherEngine::LevelModel ShapeMatcherEngine::buildLevelModel(const cv::Mat &grayLevel,
                                                                    int level,
                                                                    const TrainParams &params,
                                                                    const cv::Point2f &modelCenter) const
{
    ImageLevel grad = makeImageLevel(grayLevel, params.minContrast, level);

    const double adaptiveContrast = std::max(6.0, params.minContrast * std::pow(0.78, level));

    cv::Mat edges;
    cv::Canny(grayLevel, edges, adaptiveContrast, adaptiveContrast * 2.6, 3, true);

    struct RawPoint {
        int x = 0;
        int y = 0;
        float mag = 0.0f;
    };

    std::vector<RawPoint> rawPoints;
    rawPoints.reserve(static_cast<std::size_t>(grayLevel.total() / 8));
    const int margin = std::max(2, params.minPointDistance);
    for (int y = margin; y < grayLevel.rows - margin; ++y) {
        const uchar *edgeRow = edges.ptr<uchar>(y);
        const float *magRow = grad.mag.ptr<float>(y);
        for (int x = margin; x < grayLevel.cols - margin; ++x) {
            if (edgeRow[x] > 0 && magRow[x] >= adaptiveContrast) {
                rawPoints.push_back({x, y, magRow[x]});
            }
        }
    }

    std::sort(rawPoints.begin(), rawPoints.end(), [](const RawPoint &a, const RawPoint &b) {
        return a.mag > b.mag;
    });

    const int distance = std::max(1, params.minPointDistance - std::min(level, params.minPointDistance - 1));
    const int gridCols = (grayLevel.cols + distance - 1) / distance;
    const int gridRows = (grayLevel.rows + distance - 1) / distance;
    std::vector<uchar> occupied(static_cast<std::size_t>(gridCols * gridRows), 0);
    const int pointDivisor = 1 << std::min(level, 3);
    const int maxPoints = std::max(80, params.maxPointsPerLevel / pointDivisor);

    LevelModel model;
    model.level = level;
    model.size = grayLevel.size();
    model.center = modelCenter;
    model.points.reserve(std::min<int>(maxPoints, static_cast<int>(rawPoints.size())));

    for (const RawPoint &raw : rawPoints) {
        const int gx = raw.x / distance;
        const int gy = raw.y / distance;
        uchar &cell = occupied[static_cast<std::size_t>(gy * gridCols + gx)];
        if (cell != 0) {
            continue;
        }
        cell = 1;

        const float mag = grad.mag.at<float>(raw.y, raw.x);
        if (mag <= 1e-3f) {
            continue;
        }

        const float centerMag = grad.mag.at<float>(raw.y, raw.x);
        const float gradX = grad.unitX.at<float>(raw.y, raw.x);
        const float gradY = grad.unitY.at<float>(raw.y, raw.x);
        const double leftMag = bilinearAt(grad.mag, raw.x - gradX, raw.y - gradY);
        const double rightMag = bilinearAt(grad.mag, raw.x + gradX, raw.y + gradY);
        const double offset = parabolaOffset(leftMag, centerMag, rightMag);
        const double subX = std::clamp(raw.x + offset * gradX, 0.0, static_cast<double>(grayLevel.cols - 1));
        const double subY = std::clamp(raw.y + offset * gradY, 0.0, static_cast<double>(grayLevel.rows - 1));
        const float unitX = bilinearAt(grad.unitX, subX, subY);
        const float unitY = bilinearAt(grad.unitY, subX, subY);
        const float normalLength = std::sqrt(unitX * unitX + unitY * unitY);
        if (normalLength <= 1e-4f) {
            continue;
        }

        const float weight = static_cast<float>(std::clamp(raw.mag / (adaptiveContrast + 1.0), 0.45, 2.25));
        ModelPoint point;
        point.x = static_cast<float>(subX - model.center.x);
        point.y = static_cast<float>(subY - model.center.y);
        point.nx = unitX / normalLength;
        point.ny = unitY / normalLength;
        point.weight = weight;
        model.totalWeight += weight;
        model.points.push_back(point);

        if (static_cast<int>(model.points.size()) >= maxPoints) {
            break;
        }
    }

    return model;
}

ShapeMatcherEngine::ScoreResult ShapeMatcherEngine::evaluateCandidate(const ImageLevel &imageLevel,
                                                                       const LevelModel &modelLevel,
                                                                       const cv::Point2d &center,
                                                                       double angleDeg,
                                                                       double rejectionScore) const
{
    if (modelLevel.points.empty() || imageLevel.gray.empty()) {
        return {};
    }

    const double rad = degToRad(angleDeg);
    const double ca = std::cos(rad);
    const double sa = std::sin(rad);
    double scoreSum = 0.0;
    double consumedWeight = 0.0;
    int matchedPoints = 0;

    for (const ModelPoint &point : modelLevel.points) {
        const double px = center.x + ca * point.x + sa * point.y;
        const double py = center.y - sa * point.x + ca * point.y;
        consumedWeight += point.weight;

        if (px >= 1.0 && py >= 1.0 && px < imageLevel.gray.cols - 2.0 && py < imageLevel.gray.rows - 2.0) {
            const float mag = bilinearAt(imageLevel.mag, px, py);
            if (mag >= imageLevel.minMag) {
                const double imageNx = bilinearAt(imageLevel.unitX, px, py);
                const double imageNy = bilinearAt(imageLevel.unitY, px, py);
                const double modelNx = ca * point.nx + sa * point.ny;
                const double modelNy = -sa * point.nx + ca * point.ny;
                double dot = modelNx * imageNx + modelNy * imageNy;
                if (m_trainParams.ignorePolarity) {
                    dot = std::abs(dot);
                }
                if (dot > 0.0) {
                    scoreSum += point.weight * dot;
                    ++matchedPoints;
                }
            }
        }

        if (rejectionScore >= 0.0) {
            const double remainingWeight = modelLevel.totalWeight - consumedWeight;
            const double bestPossible = (scoreSum + remainingWeight) / modelLevel.totalWeight;
            if (bestPossible < rejectionScore) {
                return {bestPossible, matchedPoints};
            }
        }
    }

    return {scoreSum / std::max(1e-6, modelLevel.totalWeight), matchedPoints};
}

std::vector<ShapeMatcherEngine::Candidate> ShapeMatcherEngine::nonMaxSuppress(const std::vector<Candidate> &candidates,
                                                                               int maxCount,
                                                                               double maxOverlap,
                                                                               int level) const
{
    std::vector<Candidate> ordered = candidates;
    std::sort(ordered.begin(), ordered.end(), [](const Candidate &a, const Candidate &b) {
        return a.score > b.score;
    });

    std::vector<Candidate> kept;
    kept.reserve(std::min(maxCount, static_cast<int>(ordered.size())));
    for (const Candidate &candidate : ordered) {
        bool overlaps = false;
        for (const Candidate &chosen : kept) {
            if (rotatedOverlap(candidate, chosen, level) > maxOverlap) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) {
            kept.push_back(candidate);
            if (static_cast<int>(kept.size()) >= maxCount) {
                break;
            }
        }
    }
    return kept;
}

std::vector<ShapeMatcherEngine::Candidate> ShapeMatcherEngine::keepDiverseAndStrong(const std::vector<Candidate> &candidates,
                                                                                     int maxCount,
                                                                                     double maxOverlap,
                                                                                     int level) const
{
    if (candidates.empty()) {
        return {};
    }

    std::vector<Candidate> nmsSource = candidates;
    trimToTop(nmsSource, static_cast<std::size_t>(std::max(maxCount * 4, maxCount + 160)));

    std::vector<Candidate> kept = nonMaxSuppress(nmsSource, maxCount, maxOverlap, level);

    std::vector<Candidate> strongest = nmsSource;
    trimToTop(strongest, static_cast<std::size_t>(maxCount));

    const cv::Size modelSize = m_levels[std::clamp(level, 0, static_cast<int>(m_levels.size()) - 1)].size;
    const double cellSize = std::max(4.0, std::min(modelSize.width, modelSize.height) * 0.5);
    const double angleBucketSize = std::max(1.0, m_trainParams.angleStepDeg * 2.0);
    std::unordered_map<long long, Candidate> gridBest;
    gridBest.reserve(candidates.size() / 4 + 1);
    for (const Candidate &candidate : candidates) {
        const int gx = static_cast<int>(std::floor(candidate.center.x / cellSize));
        const int gy = static_cast<int>(std::floor(candidate.center.y / cellSize));
        const int angleBucket = static_cast<int>(std::lround((candidate.angleDeg + 180.0) / angleBucketSize));
        const long long key = makeGridKey(gx, gy, angleBucket);
        auto it = gridBest.find(key);
        if (it == gridBest.end() || candidate.score > it->second.score) {
            gridBest[key] = candidate;
        }
    }

    std::vector<Candidate> gridCandidates;
    gridCandidates.reserve(gridBest.size());
    for (const auto &entry : gridBest) {
        gridCandidates.push_back(entry.second);
    }
    trimToTop(gridCandidates, static_cast<std::size_t>(maxCount));

    std::sort(gridCandidates.begin(), gridCandidates.end(), [](const Candidate &a, const Candidate &b) {
        return a.score > b.score;
    });
    std::sort(kept.begin(), kept.end(), [](const Candidate &a, const Candidate &b) {
        return a.score > b.score;
    });
    std::sort(strongest.begin(), strongest.end(), [](const Candidate &a, const Candidate &b) {
        return a.score > b.score;
    });

    std::vector<Candidate> unique;
    unique.reserve(maxCount);
    const auto appendUnique = [&unique, maxCount](const Candidate &candidate) {
        if (static_cast<int>(unique.size()) >= maxCount) {
            return false;
        }
        const bool duplicate = std::any_of(unique.begin(), unique.end(), [&candidate](const Candidate &chosen) {
            return cv::norm(candidate.center - chosen.center) < 0.35
                   && std::abs(candidate.angleDeg - chosen.angleDeg) < 1e-6;
        });
        if (!duplicate) {
            unique.push_back(candidate);
        }
        return static_cast<int>(unique.size()) < maxCount;
    };

    const int gridQuota = std::min(maxCount, std::max(maxCount / 3, 80));
    for (const Candidate &candidate : gridCandidates) {
        if (static_cast<int>(unique.size()) >= gridQuota || !appendUnique(candidate)) {
            break;
        }
    }
    for (const Candidate &candidate : kept) {
        if (!appendUnique(candidate)) {
            break;
        }
    }
    for (const Candidate &candidate : strongest) {
        if (!appendUnique(candidate)) {
            break;
        }
    }

    return unique;
}

ShapeMatcherEngine::Candidate ShapeMatcherEngine::refineSubpixel(const std::vector<ImageLevel> &imagePyramid,
                                                                  const Candidate &candidate,
                                                                  double finalAngleStepDeg) const
{
    Candidate refined = candidate;
    const ImageLevel &imageLevel = imagePyramid.front();
    const LevelModel &modelLevel = m_levels.front();

    const ScoreResult initialScore = evaluateCandidate(imageLevel, modelLevel, candidate.center, candidate.angleDeg);
    const double centerScore = initialScore.score;
    const double left = evaluateCandidate(imageLevel, modelLevel, refined.center + cv::Point2d(-1.0, 0.0), refined.angleDeg).score;
    const double right = evaluateCandidate(imageLevel, modelLevel, refined.center + cv::Point2d(1.0, 0.0), refined.angleDeg).score;
    const double up = evaluateCandidate(imageLevel, modelLevel, refined.center + cv::Point2d(0.0, -1.0), refined.angleDeg).score;
    const double down = evaluateCandidate(imageLevel, modelLevel, refined.center + cv::Point2d(0.0, 1.0), refined.angleDeg).score;

    refined.center.x += parabolaOffset(left, centerScore, right);
    refined.center.y += parabolaOffset(up, centerScore, down);

    const double angleStep = std::max(0.03, finalAngleStepDeg);
    const double angleLeft = evaluateCandidate(imageLevel, modelLevel, refined.center, refined.angleDeg - angleStep).score;
    const double angleCenter = evaluateCandidate(imageLevel, modelLevel, refined.center, refined.angleDeg).score;
    const double angleRight = evaluateCandidate(imageLevel, modelLevel, refined.center, refined.angleDeg + angleStep).score;
    refined.angleDeg = normalizeAngleDeg(refined.angleDeg + parabolaOffset(angleLeft, angleCenter, angleRight) * angleStep);

    const ScoreResult finalScore = evaluateCandidate(imageLevel, modelLevel, refined.center, refined.angleDeg);
    if (finalScore.score + 1e-6 < initialScore.score) {
        refined = candidate;
        refined.score = initialScore.score;
        refined.matchedPoints = initialScore.matchedPoints;
        return refined;
    }

    refined.score = finalScore.score;
    refined.matchedPoints = finalScore.matchedPoints;
    return refined;
}

double ShapeMatcherEngine::grayConsistencyScore(const cv::Mat &gray, const Candidate &candidate) const
{
    if (gray.empty() || m_templateGray32.empty() || m_modelSize.empty()) {
        return 0.0;
    }
    if (!std::isfinite(candidate.center.x)
        || !std::isfinite(candidate.center.y)
        || !std::isfinite(candidate.angleDeg)) {
        return 0.0;
    }

    const auto sampleGray = [](const cv::Mat &image, double x, double y, double *value) {
        if (!std::isfinite(x) || !std::isfinite(y)) {
            return false;
        }
        if (x < 0.0 || y < 0.0 || x >= image.cols - 1 || y >= image.rows - 1) {
            return false;
        }
        const int x0 = static_cast<int>(std::floor(x));
        const int y0 = static_cast<int>(std::floor(y));
        const double ax = x - x0;
        const double ay = y - y0;
        const uchar *row0 = image.ptr<uchar>(y0);
        const uchar *row1 = image.ptr<uchar>(y0 + 1);
        const double v00 = row0[x0];
        const double v01 = row0[x0 + 1];
        const double v10 = row1[x0];
        const double v11 = row1[x0 + 1];
        *value = (1.0 - ay) * ((1.0 - ax) * v00 + ax * v01)
                 + ay * ((1.0 - ax) * v10 + ax * v11);
        return true;
    };

    const double rad = degToRad(candidate.angleDeg);
    const double ca = std::cos(rad);
    const double sa = std::sin(rad);
    const int sampleStep = std::max(1, std::min(m_modelSize.width, m_modelSize.height) / 260);

    double templateSum = 0.0;
    double patchSum = 0.0;
    int count = 0;
    for (int y = 0; y < m_templateGray32.rows; y += sampleStep) {
        const float *templateRow = m_templateGray32.ptr<float>(y);
        for (int x = 0; x < m_templateGray32.cols; x += sampleStep) {
            const double dx = x - m_modelCenter.x;
            const double dy = y - m_modelCenter.y;
            const double sx = candidate.center.x + ca * dx + sa * dy;
            const double sy = candidate.center.y - sa * dx + ca * dy;
            double sampled = 0.0;
            if (!sampleGray(gray, sx, sy, &sampled)) {
                continue;
            }
            templateSum += templateRow[x];
            patchSum += sampled;
            ++count;
        }
    }

    if (count < 64) {
        return 0.0;
    }

    const double templateMean = templateSum / count;
    const double patchMean = patchSum / count;
    double numerator = 0.0;
    double templateEnergy = 0.0;
    double patchEnergy = 0.0;
    for (int y = 0; y < m_templateGray32.rows; y += sampleStep) {
        const float *templateRow = m_templateGray32.ptr<float>(y);
        for (int x = 0; x < m_templateGray32.cols; x += sampleStep) {
            const double dx = x - m_modelCenter.x;
            const double dy = y - m_modelCenter.y;
            const double sx = candidate.center.x + ca * dx + sa * dy;
            const double sy = candidate.center.y - sa * dx + ca * dy;
            double sampled = 0.0;
            if (!sampleGray(gray, sx, sy, &sampled)) {
                continue;
            }
            const double tv = templateRow[x] - templateMean;
            const double pv = sampled - patchMean;
            numerator += tv * pv;
            templateEnergy += tv * tv;
            patchEnergy += pv * pv;
        }
    }

    if (templateEnergy <= 1e-6 || patchEnergy <= 1e-6) {
        return 0.0;
    }

    const double ncc = numerator / std::sqrt(templateEnergy * patchEnergy);
    return std::clamp((ncc + 1.0) * 0.5, 0.0, 1.0);
}

std::vector<ShapeMatcherEngine::Candidate> ShapeMatcherEngine::estimateGlobalPoseSeeds(const SearchImageData &searchData,
                                                                                        int topLevel,
                                                                                        const ImageLevel &topImage,
                                                                                        const LevelModel &topModel) const
{
    std::vector<Candidate> seeds;
    if (m_poseGray.empty()
        || m_poseTrainDesc.empty()
        || searchData.poseDesc.empty()
        || m_poseTrainPoints.size() < 16
        || searchData.posePoints.size() < 16
        || topLevel < 0) {
        return seeds;
    }

    std::vector<std::vector<cv::DMatch>> knnMatches;
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    matcher.knnMatch(m_poseTrainDesc, searchData.poseDesc, knnMatches, 2);

    std::vector<cv::Point2f> trainPoints;
    std::vector<cv::Point2f> searchPoints;
    trainPoints.reserve(knnMatches.size());
    searchPoints.reserve(knnMatches.size());
    for (const auto &pair : knnMatches) {
        if (pair.size() < 2) {
            continue;
        }
        const cv::DMatch &best = pair[0];
        const cv::DMatch &second = pair[1];
        if (best.distance >= 0.76f * second.distance) {
            continue;
        }
        if (best.queryIdx < 0 || best.queryIdx >= static_cast<int>(m_poseTrainPoints.size())
            || best.trainIdx < 0 || best.trainIdx >= static_cast<int>(searchData.posePoints.size())) {
            continue;
        }
        trainPoints.push_back(m_poseTrainPoints[best.queryIdx]);
        searchPoints.push_back(searchData.posePoints[best.trainIdx]);
    }

    if (trainPoints.size() < 12) {
        return seeds;
    }

    cv::Mat inliers;
    const cv::Mat affine = cv::estimateAffinePartial2D(trainPoints,
                                                       searchPoints,
                                                       inliers,
                                                       cv::RANSAC,
                                                       5.0,
                                                       3000,
                                                       0.995,
                                                       10);
    if (affine.empty() || affine.rows != 2 || affine.cols != 3) {
        return seeds;
    }

    const int inlierCount = inliers.empty() ? 0 : cv::countNonZero(inliers);
    if (inlierCount < 10 || inlierCount < static_cast<int>(trainPoints.size() * 0.18)) {
        return seeds;
    }

    const double a00 = affine.at<double>(0, 0);
    const double a01 = affine.at<double>(0, 1);
    const double a10 = affine.at<double>(1, 0);
    const double a11 = affine.at<double>(1, 1);
    const double tx = affine.at<double>(0, 2);
    const double ty = affine.at<double>(1, 2);
    if (!std::isfinite(a00) || !std::isfinite(a01) || !std::isfinite(a10) || !std::isfinite(a11)
        || !std::isfinite(tx) || !std::isfinite(ty)) {
        return seeds;
    }

    const cv::Point2d trainCenterSmall(m_referenceCenter.x * m_poseScale, m_referenceCenter.y * m_poseScale);
    const cv::Point2d searchCenterSmall(a00 * trainCenterSmall.x + a01 * trainCenterSmall.y + tx,
                                        a10 * trainCenterSmall.x + a11 * trainCenterSmall.y + ty);
    const cv::Point2d fullCenter(searchCenterSmall.x / std::max(1e-9, searchData.poseScale),
                                 searchCenterSmall.y / std::max(1e-9, searchData.poseScale));
    if (!std::isfinite(fullCenter.x) || !std::isfinite(fullCenter.y)) {
        return seeds;
    }

    const double affineAngle = normalizeAngleDeg(std::atan2(a01, a00) * 180.0 / kPi);
    const double altAffineAngle = normalizeAngleDeg(std::atan2(a10, a00) * 180.0 / kPi);
    const double topScale = static_cast<double>(1 << topLevel);
    const cv::Point2d topCenter(fullCenter.x / topScale, fullCenter.y / topScale);

    const std::array<double, 4> angleSeeds {
        affineAngle,
        normalizeAngleDeg(affineAngle + m_trainParams.angleStepDeg),
        normalizeAngleDeg(affineAngle - m_trainParams.angleStepDeg),
        altAffineAngle
    };
    const std::array<cv::Point2d, 5> offsets {
        cv::Point2d(0.0, 0.0),
        cv::Point2d(2.0, 0.0),
        cv::Point2d(-2.0, 0.0),
        cv::Point2d(0.0, 2.0),
        cv::Point2d(0.0, -2.0)
    };

    for (const double angle : angleSeeds) {
        if (angle < m_trainParams.angleStartDeg - 1e-6
            || angle > m_trainParams.angleStartDeg + m_trainParams.angleExtentDeg + 1e-6) {
            continue;
        }
        for (const cv::Point2d &offset : offsets) {
            Candidate candidate;
            candidate.center = topCenter + offset;
            candidate.angleDeg = angle;
            const ScoreResult score = evaluateCandidate(topImage, topModel, candidate.center, candidate.angleDeg);
            candidate.score = std::max(score.score, 0.72);
            candidate.matchedPoints = score.matchedPoints;
            seeds.push_back(candidate);
        }
    }

    return seeds;
}

ShapeMatcherEngine::Match ShapeMatcherEngine::makeMatch(const Candidate &candidate,
                                                         double elapsedMs,
                                                         const std::string &diagnostics) const
{
    Match match;
    match.center = candidate.center;
    match.angleDeg = candidate.angleDeg;
    match.score = candidate.score;
    match.matchedPoints = candidate.matchedPoints;
    match.elapsedMs = elapsedMs;
    match.diagnostics = diagnostics;
    match.corners = makeCorners(candidate.center, candidate.angleDeg);
    return match;
}

double ShapeMatcherEngine::rotatedOverlap(const Candidate &a, const Candidate &b, int level) const
{
    if (m_levels.empty()) {
        return 0.0;
    }

    level = std::clamp(level, 0, static_cast<int>(m_levels.size()) - 1);
    const cv::Size2f size(static_cast<float>(m_levels[level].size.width), static_cast<float>(m_levels[level].size.height));
    const cv::RotatedRect rectA(cv::Point2f(static_cast<float>(a.center.x), static_cast<float>(a.center.y)), size, static_cast<float>(a.angleDeg));
    const cv::RotatedRect rectB(cv::Point2f(static_cast<float>(b.center.x), static_cast<float>(b.center.y)), size, static_cast<float>(b.angleDeg));

    std::vector<cv::Point2f> intersection;
    const int state = cv::rotatedRectangleIntersection(rectA, rectB, intersection);
    if (state == cv::INTERSECT_NONE || intersection.empty()) {
        return 0.0;
    }

    const double areaA = size.width * size.height;
    const double areaB = areaA;
    const double intersectionArea = std::abs(cv::contourArea(intersection));
    return intersectionArea / std::max(1.0, std::min(areaA, areaB));
}

std::array<cv::Point2d, 4> ShapeMatcherEngine::makeCorners(const cv::Point2d &center, double angleDeg) const
{
    const double rad = degToRad(angleDeg);
    const double ca = std::cos(rad);
    const double sa = std::sin(rad);

    const std::array<cv::Point2d, 4> local = {
        cv::Point2d(-m_modelCenter.x, -m_modelCenter.y),
        cv::Point2d(m_modelSize.width - 1 - m_modelCenter.x, -m_modelCenter.y),
        cv::Point2d(m_modelSize.width - 1 - m_modelCenter.x, m_modelSize.height - 1 - m_modelCenter.y),
        cv::Point2d(-m_modelCenter.x, m_modelSize.height - 1 - m_modelCenter.y),
    };

    std::array<cv::Point2d, 4> corners;
    for (std::size_t i = 0; i < local.size(); ++i) {
        corners[i] = cv::Point2d(center.x + ca * local[i].x + sa * local[i].y,
                                 center.y - sa * local[i].x + ca * local[i].y);
    }
    return corners;
}
