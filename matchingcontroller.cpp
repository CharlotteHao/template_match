#include "matchingcontroller.h"

#include <QImage>
#include <QVariantMap>

#include <algorithm>
#include <cmath>

#include "matchingimageutils.h"

MatchingController::MatchingController(MatchingModel *model,
                                       MatchingImageProvider *imageProvider,
                                       std::unique_ptr<TemplateMatchingAlgorithm> algorithm,
                                       QObject *parent)
    : QObject(parent)
    , m_model(model)
    , m_imageProvider(imageProvider)
    , m_algorithm(std::move(algorithm))
{
    if (!m_algorithm) {
        m_algorithm = createDefaultTemplateMatchingAlgorithm();
    }
}

bool MatchingController::loadTemplateImage(const QUrl &url)
{
    if (!m_model) {
        return false;
    }

    const QString path = url.toLocalFile();
    const QImage qImage(path);
    if (qImage.isNull()) {
        m_model->setStatus(QStringLiteral("Image 1 load failed: %1").arg(path));
        return false;
    }

    const cv::Mat image = qImageToBgr(qImage);
    if (image.empty()) {
        m_model->setStatus(QStringLiteral("Image 1 conversion failed: %1").arg(path));
        return false;
    }

    if (m_imageProvider) {
        m_imageProvider->setTemplateImages(makeDisplayPreview(qImage), qImage.convertToFormat(QImage::Format_RGBA8888));
    }
    const QString source = QStringLiteral("image://matching/template/%1").arg(++m_templateRevision);
    m_model->setTemplateImage(image, source);
    m_model->clearModel();
    m_model->clearResult();
    if (m_algorithm) {
        m_algorithm->reset();
    }
    m_model->setStatus(QStringLiteral("Image 1 loaded: %1x%2; draw template ROI").arg(image.cols).arg(image.rows));
    return true;
}

bool MatchingController::loadSearchImage(const QUrl &url)
{
    if (!m_model) {
        return false;
    }

    const QString path = url.toLocalFile();
    const QImage qImage(path);
    if (qImage.isNull()) {
        m_model->setStatus(QStringLiteral("Image 2 load failed: %1").arg(path));
        return false;
    }

    const cv::Mat image = qImageToBgr(qImage);
    if (image.empty()) {
        m_model->setStatus(QStringLiteral("Image 2 conversion failed: %1").arg(path));
        return false;
    }

    if (m_imageProvider) {
        m_imageProvider->setSearchImages(makeDisplayPreview(qImage), qImage.convertToFormat(QImage::Format_RGBA8888));
    }
    const QString source = QStringLiteral("image://matching/search/%1").arg(++m_searchRevision);
    m_model->setSearchImage(image, source);
    m_model->clearResult();
    m_model->setStatus(QStringLiteral("Image 2 loaded: %1x%2").arg(image.cols).arg(image.rows));
    return true;
}

bool MatchingController::createModel(double x,
                                     double y,
                                     double width,
                                     double height,
                                     int pyramidLevels,
                                     double minContrast,
                                     double angleStart,
                                     double angleExtent,
                                     double angleStep)
{
    if (!m_model || !m_algorithm) {
        return false;
    }

    const cv::Mat &templateImage = m_model->templateImage();
    if (templateImage.empty()) {
        m_model->setStatus(QStringLiteral("Load image 1 first"));
        return false;
    }

    if (width <= 0.0 || height <= 0.0) {
        m_model->setStatus(QStringLiteral("Draw a template ROI on image 1"));
        return false;
    }

    const int rx = std::clamp(static_cast<int>(std::floor(x)), 0, templateImage.cols - 1);
    const int ry = std::clamp(static_cast<int>(std::floor(y)), 0, templateImage.rows - 1);
    const int rw = std::clamp(static_cast<int>(std::round(width)), 1, templateImage.cols - rx);
    const int rh = std::clamp(static_cast<int>(std::round(height)), 1, templateImage.rows - ry);

    TemplateTrainRequest request;
    request.roi = cv::Rect(rx, ry, rw, rh);
    request.pyramidLevels = pyramidLevels;
    request.minContrast = minContrast;
    request.angleStartDeg = angleStart;
    request.angleExtentDeg = angleExtent;
    request.angleStepDeg = angleStep;

    TemplateModelSummary summary;
    std::string error;
    if (!m_algorithm->train(templateImage, request, &summary, &error)) {
        m_model->setModelInfo(QStringLiteral("Template model creation failed"), false);
        m_model->setStatus(QString::fromStdString(error));
        return false;
    }

    const QString modelInfo = QStringLiteral("Model: %1x%2, %3 levels, base %4 edge points, angle [%5, %6] step %7")
                                  .arg(summary.modelSize.width)
                                  .arg(summary.modelSize.height)
                                  .arg(summary.pyramidLevels)
                                  .arg(summary.basePointCount)
                                  .arg(summary.angleStartDeg, 0, 'f', 1)
                                  .arg(summary.angleEndDeg, 0, 'f', 1)
                                  .arg(summary.angleStepDeg, 0, 'f', 2);
    m_model->setModelInfo(modelInfo, true);
    m_model->setTemplateFeaturePoints(m_algorithm->templateFeaturePoints());
    m_model->setTemplatePyramidFeaturePoints(m_algorithm->templateFeaturePyramidPoints());
    m_model->clearResult();
    m_model->setStatus(QStringLiteral("Template model created"));
    return true;
}

bool MatchingController::findMatch(double minScore, int maxMatches, double maxOverlap, int coarseStride, bool subpixel)
{
    return findMatchImpl(minScore, maxMatches, maxOverlap, coarseStride, subpixel, {});
}

bool MatchingController::findMatchInSearchRoi(double minScore,
                                              int maxMatches,
                                              double maxOverlap,
                                              int coarseStride,
                                              bool subpixel,
                                              double x,
                                              double y,
                                              double width,
                                              double height)
{
    if (!m_model || m_model->searchImage().empty()) {
        return findMatchImpl(minScore, maxMatches, maxOverlap, coarseStride, subpixel, {});
    }

    const cv::Mat &searchImage = m_model->searchImage();
    if (width <= 0.0 || height <= 0.0) {
        return findMatchImpl(minScore, maxMatches, maxOverlap, coarseStride, subpixel, {});
    }

    const int rx = std::clamp(static_cast<int>(std::floor(x)), 0, searchImage.cols - 1);
    const int ry = std::clamp(static_cast<int>(std::floor(y)), 0, searchImage.rows - 1);
    const int rw = std::clamp(static_cast<int>(std::round(width)), 1, searchImage.cols - rx);
    const int rh = std::clamp(static_cast<int>(std::round(height)), 1, searchImage.rows - ry);
    return findMatchImpl(minScore, maxMatches, maxOverlap, coarseStride, subpixel, cv::Rect(rx, ry, rw, rh));
}

bool MatchingController::findMatchImpl(double minScore,
                                       int maxMatches,
                                       double maxOverlap,
                                       int coarseStride,
                                       bool subpixel,
                                       const cv::Rect &searchRoi)
{
    if (!m_model || !m_algorithm) {
        return false;
    }
    if (!m_algorithm->isTrained()) {
        m_model->setStatus(QStringLiteral("Create template model first"));
        return false;
    }
    if (m_model->searchImage().empty()) {
        m_model->setStatus(QStringLiteral("Load image 2 first"));
        return false;
    }

    m_model->clearResult();

    TemplateMatchRequest request;
    request.minScore = minScore;
    request.maxMatches = maxMatches;
    request.maxOverlap = maxOverlap;
    request.coarseStride = coarseStride;
    request.subpixel = subpixel;
    request.searchRoi = searchRoi;

    std::string error;
    const std::vector<TemplateMatchResult> matches = m_algorithm->match(m_model->searchImage(), request, &error);
    if (matches.empty()) {
        m_model->setStatus(QString::fromStdString(error));
        return false;
    }

    const TemplateMatchResult &match = matches.front();
    QVariantList corners;
    for (const cv::Point2d &corner : match.corners) {
        QVariantMap point;
        point.insert(QStringLiteral("x"), corner.x);
        point.insert(QStringLiteral("y"), corner.y);
        corners.push_back(point);
    }

    QString resultInfo = QStringLiteral("Center (%1, %2), angle %3 deg, score %4, points %5, elapsed %6 ms")
                                   .arg(match.center.x, 0, 'f', 2)
                                   .arg(match.center.y, 0, 'f', 2)
                                   .arg(match.angleDeg, 0, 'f', 3)
                                   .arg(match.score, 0, 'f', 4)
                                   .arg(match.matchedPoints)
                                   .arg(match.elapsedMs, 0, 'f', 1);
    if (!match.diagnostics.empty()) {
        resultInfo += QStringLiteral("\nTiming: %1").arg(QString::fromStdString(match.diagnostics));
    }
    if (!searchRoi.empty()) {
        resultInfo += QStringLiteral("\nSearch ROI: x=%1 y=%2 w=%3 h=%4")
                          .arg(searchRoi.x)
                          .arg(searchRoi.y)
                          .arg(searchRoi.width)
                          .arg(searchRoi.height);
    }
    m_model->setMatchResult(resultInfo,
                            corners,
                            match.center.x,
                            match.center.y,
                            match.score,
                            match.angleDeg);
    m_model->setSearchFeaturePoints(m_algorithm->transformedFeaturePoints(match));
    m_model->setStatus(QStringLiteral("Matching finished"));
    return true;
}

void MatchingController::clearResult()
{
    if (!m_model) {
        return;
    }
    m_model->clearResult();
    m_model->setStatus(QStringLiteral("Result cleared"));
}
