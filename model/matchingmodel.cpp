#include "matchingmodel.h"

MatchingModel::MatchingModel(QObject *parent)
    : QObject(parent)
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

void MatchingModel::setTemplateImage(const cv::Mat &image, const QString &source)
{
    m_templateImage = image;
    m_templateImageSource = source;
    emit templateImageChanged();
}

void MatchingModel::setSearchImage(const cv::Mat &image, const QString &source)
{
    m_searchImage = image;
    m_searchImageSource = source;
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
    setModelInfo(QStringLiteral("尚未创建模板模型"), false);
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
    m_resultInfo = QStringLiteral("尚未匹配");
    m_resultCorners.clear();
    m_resultCenterX = 0.0;
    m_resultCenterY = 0.0;
    m_resultScore = 0.0;
    m_resultAngle = 0.0;
    m_hasResult = false;
    emit resultChanged();
}
