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
        m_model->setStatus(QStringLiteral("图 1 加载失败：%1").arg(path));
        return false;
    }

    const cv::Mat image = qImageToBgr(qImage);
    if (image.empty()) {
        m_model->setStatus(QStringLiteral("图 1 转换失败：%1").arg(path));
        return false;
    }

    if (m_imageProvider) {
        m_imageProvider->setTemplateImage(makeDisplayPreview(qImage));
    }
    const QString source = QStringLiteral("image://matching/template/%1").arg(++m_templateRevision);
    m_model->setTemplateImage(image, source);
    m_model->clearModel();
    m_model->clearResult();
    if (m_algorithm) {
        m_algorithm->reset();
    }
    m_model->setStatus(QStringLiteral("图 1 已加载：%1x%2，请拖拽框选模板").arg(image.cols).arg(image.rows));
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
        m_model->setStatus(QStringLiteral("图 2 加载失败：%1").arg(path));
        return false;
    }

    const cv::Mat image = qImageToBgr(qImage);
    if (image.empty()) {
        m_model->setStatus(QStringLiteral("图 2 转换失败：%1").arg(path));
        return false;
    }

    if (m_imageProvider) {
        m_imageProvider->setSearchImage(makeDisplayPreview(qImage));
    }
    const QString source = QStringLiteral("image://matching/search/%1").arg(++m_searchRevision);
    m_model->setSearchImage(image, source);
    m_model->clearResult();
    m_model->setStatus(QStringLiteral("图 2 已加载：%1x%2").arg(image.cols).arg(image.rows));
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
        m_model->setStatus(QStringLiteral("请先加载图 1"));
        return false;
    }

    if (width <= 0.0 || height <= 0.0) {
        m_model->setStatus(QStringLiteral("请在图 1 上拖拽一个模板 ROI"));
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
        m_model->setModelInfo(QStringLiteral("模板模型创建失败"), false);
        m_model->setStatus(QString::fromStdString(error));
        return false;
    }

    const QString modelInfo = QStringLiteral("模型：%1x%2，%3 层，底层 %4 个边缘点，角度 [%5, %6] step %7")
                                  .arg(summary.modelSize.width)
                                  .arg(summary.modelSize.height)
                                  .arg(summary.pyramidLevels)
                                  .arg(summary.basePointCount)
                                  .arg(summary.angleStartDeg, 0, 'f', 1)
                                  .arg(summary.angleEndDeg, 0, 'f', 1)
                                  .arg(summary.angleStepDeg, 0, 'f', 2);
    m_model->setModelInfo(modelInfo, true);
    m_model->clearResult();
    m_model->setStatus(QStringLiteral("模板模型创建成功"));
    return true;
}

bool MatchingController::findMatch(double minScore, int maxMatches, double maxOverlap, int coarseStride, bool subpixel)
{
    if (!m_model || !m_algorithm) {
        return false;
    }
    if (!m_algorithm->isTrained()) {
        m_model->setStatus(QStringLiteral("请先创建模板模型"));
        return false;
    }
    if (m_model->searchImage().empty()) {
        m_model->setStatus(QStringLiteral("请先加载图 2"));
        return false;
    }

    m_model->clearResult();

    TemplateMatchRequest request;
    request.minScore = minScore;
    request.maxMatches = maxMatches;
    request.maxOverlap = maxOverlap;
    request.coarseStride = coarseStride;
    request.subpixel = subpixel;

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

    const QString resultInfo = QStringLiteral("中心 (%1, %2)，角度 %3°，分数 %4，点数 %5，耗时 %6 ms")
                                   .arg(match.center.x, 0, 'f', 2)
                                   .arg(match.center.y, 0, 'f', 2)
                                   .arg(match.angleDeg, 0, 'f', 3)
                                   .arg(match.score, 0, 'f', 4)
                                   .arg(match.matchedPoints)
                                   .arg(match.elapsedMs, 0, 'f', 1);
    m_model->setMatchResult(resultInfo,
                            corners,
                            match.center.x,
                            match.center.y,
                            match.score,
                            match.angleDeg);
    m_model->setStatus(QStringLiteral("匹配完成"));
    return true;
}

void MatchingController::clearResult()
{
    if (!m_model) {
        return;
    }
    m_model->clearResult();
    m_model->setStatus(QStringLiteral("结果已清除"));
}
