#include "matchingmodel.h"

MatchingModel::MatchingModel(QObject *parent)
    : QObject(parent)
    , m_status(QStringLiteral("Load image 1, draw ROI, then create model"))
    , m_modelInfo(QStringLiteral("No template model"))
    , m_resultInfo(QStringLiteral("No match"))
{
}

QString MatchingModel::templateImageSource() const
{
    return m_templateImageSource;
}

QString MatchingModel::searchImageSource() const
{
    return m_searchImageSource;
}

int MatchingModel::templateImageWidth() const
{
    return m_templateImage.cols;
}

int MatchingModel::templateImageHeight() const
{
    return m_templateImage.rows;
}

int MatchingModel::searchImageWidth() const
{
    return m_searchImage.cols;
}

int MatchingModel::searchImageHeight() const
{
    return m_searchImage.rows;
}

QString MatchingModel::status() const
{
    return m_status;
}

QString MatchingModel::modelInfo() const
{
    return m_modelInfo;
}

QString MatchingModel::resultInfo() const
{
    return m_resultInfo;
}

QVariantList MatchingModel::resultCorners() const
{
    return m_resultCorners;
}

double MatchingModel::resultCenterX() const
{
    return m_resultCenterX;
}

double MatchingModel::resultCenterY() const
{
    return m_resultCenterY;
}

double MatchingModel::resultScore() const
{
    return m_resultScore;
}

double MatchingModel::resultAngle() const
{
    return m_resultAngle;
}

int MatchingModel::templateFeaturePointCount() const
{
    return static_cast<int>(m_templateFeaturePoints.size());
}

int MatchingModel::templatePyramidFeaturePointCount() const
{
    return static_cast<int>(m_templatePyramidFeaturePoints.size());
}

int MatchingModel::searchFeaturePointCount() const
{
    return static_cast<int>(m_searchFeaturePoints.size());
}

bool MatchingModel::hasModel() const
{
    return m_hasModel;
}

bool MatchingModel::hasResult() const
{
    return m_hasResult;
}

const cv::Mat &MatchingModel::templateImage() const
{
    return m_templateImage;
}

const cv::Mat &MatchingModel::searchImage() const
{
    return m_searchImage;
}

const std::vector<QPointF> &MatchingModel::templateFeaturePoints() const
{
    return m_templateFeaturePoints;
}

const std::vector<QPointF> &MatchingModel::templatePyramidFeaturePoints() const
{
    return m_templatePyramidFeaturePoints;
}

const std::vector<QPointF> &MatchingModel::searchFeaturePoints() const
{
    return m_searchFeaturePoints;
}

void MatchingModel::setTemplateImage(const cv::Mat &image, const QString &source)
{
    m_templateImage = image;
    m_templateImageSource = source;
    clearFeaturePoints();
    emit templateImageChanged();
}

void MatchingModel::setSearchImage(const cv::Mat &image, const QString &source)
{
    m_searchImage = image;
    m_searchImageSource = source;
    clearSearchFeaturePoints();
    emit searchImageChanged();
}

void MatchingModel::setStatus(const QString &status)
{
    if (m_status == status) {
        return;
    }
    m_status = status;
    emit statusChanged();
}

void MatchingModel::setModelInfo(const QString &modelInfo, bool hasModel)
{
    m_modelInfo = modelInfo;
    m_hasModel = hasModel;
    emit modelInfoChanged();
}

void MatchingModel::clearModel()
{
    const bool hadFeaturePoints = !m_templateFeaturePoints.empty()
                                  || !m_templatePyramidFeaturePoints.empty()
                                  || !m_searchFeaturePoints.empty();
    m_templateFeaturePoints.clear();
    m_templatePyramidFeaturePoints.clear();
    m_searchFeaturePoints.clear();
    if (hadFeaturePoints) {
        emit featurePointsChanged();
    }
    setModelInfo(QStringLiteral("No template model"), false);
}

void MatchingModel::setTemplateFeaturePoints(const std::vector<cv::Point2d> &points)
{
    m_templateFeaturePoints.clear();
    m_templateFeaturePoints.reserve(points.size());
    for (const cv::Point2d &point : points) {
        m_templateFeaturePoints.emplace_back(point.x, point.y);
    }
    emit featurePointsChanged();
}

void MatchingModel::setTemplatePyramidFeaturePoints(const std::vector<std::vector<cv::Point2d>> &levels)
{
    m_templatePyramidFeaturePoints.clear();
    std::size_t total = 0;
    for (std::size_t level = 1; level < levels.size(); ++level) {
        total += levels[level].size();
    }
    m_templatePyramidFeaturePoints.reserve(total);
    for (std::size_t level = 1; level < levels.size(); ++level) {
        for (const cv::Point2d &point : levels[level]) {
            m_templatePyramidFeaturePoints.emplace_back(point.x, point.y);
        }
    }
    emit featurePointsChanged();
}

void MatchingModel::setSearchFeaturePoints(const std::vector<cv::Point2d> &points)
{
    m_searchFeaturePoints.clear();
    m_searchFeaturePoints.reserve(points.size());
    for (const cv::Point2d &point : points) {
        m_searchFeaturePoints.emplace_back(point.x, point.y);
    }
    emit featurePointsChanged();
}

void MatchingModel::clearFeaturePoints()
{
    const bool hadFeaturePoints = !m_templateFeaturePoints.empty()
                                  || !m_templatePyramidFeaturePoints.empty()
                                  || !m_searchFeaturePoints.empty();
    m_templateFeaturePoints.clear();
    m_templatePyramidFeaturePoints.clear();
    m_searchFeaturePoints.clear();
    if (hadFeaturePoints) {
        emit featurePointsChanged();
    }
}

void MatchingModel::clearSearchFeaturePoints()
{
    const bool hadFeaturePoints = !m_searchFeaturePoints.empty();
    m_searchFeaturePoints.clear();
    if (hadFeaturePoints) {
        emit featurePointsChanged();
    }
}

void MatchingModel::setMatchResult(const QString &resultInfo,
                                   const QVariantList &corners,
                                   double centerX,
                                   double centerY,
                                   double score,
                                   double angle)
{
    m_resultInfo = resultInfo;
    m_resultCorners = corners;
    m_resultCenterX = centerX;
    m_resultCenterY = centerY;
    m_resultScore = score;
    m_resultAngle = angle;
    m_hasResult = true;
    emit resultChanged();
}

void MatchingModel::clearResult()
{
    m_resultInfo = QStringLiteral("No match");
    m_resultCorners.clear();
    const bool hadSearchFeaturePoints = !m_searchFeaturePoints.empty();
    m_searchFeaturePoints.clear();
    m_resultCenterX = 0.0;
    m_resultCenterY = 0.0;
    m_resultScore = 0.0;
    m_resultAngle = 0.0;
    m_hasResult = false;
    emit resultChanged();
    if (hadSearchFeaturePoints) {
        emit featurePointsChanged();
    }
}
