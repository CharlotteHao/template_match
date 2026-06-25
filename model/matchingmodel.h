#pragma once

#include <QObject>
#include <QPointF>
#include <QString>
#include <QVariantList>

#include <vector>

#include <opencv2/core.hpp>

class MatchingModel : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString templateImageSource READ templateImageSource NOTIFY templateImageChanged)
    Q_PROPERTY(QString searchImageSource READ searchImageSource NOTIFY searchImageChanged)
    Q_PROPERTY(int templateImageWidth READ templateImageWidth NOTIFY templateImageChanged)
    Q_PROPERTY(int templateImageHeight READ templateImageHeight NOTIFY templateImageChanged)
    Q_PROPERTY(int searchImageWidth READ searchImageWidth NOTIFY searchImageChanged)
    Q_PROPERTY(int searchImageHeight READ searchImageHeight NOTIFY searchImageChanged)
    Q_PROPERTY(QString status READ status NOTIFY statusChanged)
    Q_PROPERTY(QString modelInfo READ modelInfo NOTIFY modelInfoChanged)
    Q_PROPERTY(QString resultInfo READ resultInfo NOTIFY resultChanged)
    Q_PROPERTY(QVariantList resultCorners READ resultCorners NOTIFY resultChanged)
    Q_PROPERTY(double resultCenterX READ resultCenterX NOTIFY resultChanged)
    Q_PROPERTY(double resultCenterY READ resultCenterY NOTIFY resultChanged)
    Q_PROPERTY(double resultScore READ resultScore NOTIFY resultChanged)
    Q_PROPERTY(double resultAngle READ resultAngle NOTIFY resultChanged)
    Q_PROPERTY(int templateFeaturePointCount READ templateFeaturePointCount NOTIFY featurePointsChanged)
    Q_PROPERTY(int templatePyramidFeaturePointCount READ templatePyramidFeaturePointCount NOTIFY featurePointsChanged)
    Q_PROPERTY(int searchFeaturePointCount READ searchFeaturePointCount NOTIFY featurePointsChanged)
    Q_PROPERTY(bool hasModel READ hasModel NOTIFY modelInfoChanged)
    Q_PROPERTY(bool hasResult READ hasResult NOTIFY resultChanged)

public:
    explicit MatchingModel(QObject *parent = nullptr);

    QString templateImageSource() const;
    QString searchImageSource() const;
    int templateImageWidth() const;
    int templateImageHeight() const;
    int searchImageWidth() const;
    int searchImageHeight() const;
    QString status() const;
    QString modelInfo() const;
    QString resultInfo() const;
    QVariantList resultCorners() const;
    double resultCenterX() const;
    double resultCenterY() const;
    double resultScore() const;
    double resultAngle() const;
    int templateFeaturePointCount() const;
    int templatePyramidFeaturePointCount() const;
    int searchFeaturePointCount() const;
    bool hasModel() const;
    bool hasResult() const;

    const cv::Mat &templateImage() const;
    const cv::Mat &searchImage() const;
    const std::vector<QPointF> &templateFeaturePoints() const;
    const std::vector<QPointF> &templatePyramidFeaturePoints() const;
    const std::vector<QPointF> &searchFeaturePoints() const;

    void setTemplateImage(const cv::Mat &image, const QString &source);
    void setSearchImage(const cv::Mat &image, const QString &source);
    void setStatus(const QString &status);
    void setModelInfo(const QString &modelInfo, bool hasModel);
    void clearModel();
    void setTemplateFeaturePoints(const std::vector<cv::Point2d> &points);
    void setTemplatePyramidFeaturePoints(const std::vector<std::vector<cv::Point2d>> &levels);
    void setSearchFeaturePoints(const std::vector<cv::Point2d> &points);
    void clearFeaturePoints();
    void clearSearchFeaturePoints();
    void setMatchResult(const QString &resultInfo,
                        const QVariantList &corners,
                        double centerX,
                        double centerY,
                        double score,
                        double angle);
    void clearResult();

signals:
    void templateImageChanged();
    void searchImageChanged();
    void statusChanged();
    void modelInfoChanged();
    void resultChanged();
    void featurePointsChanged();

private:
    QString m_templateImageSource;
    QString m_searchImageSource;
    cv::Mat m_templateImage;
    cv::Mat m_searchImage;
    QString m_status;
    QString m_modelInfo;
    QString m_resultInfo;
    QVariantList m_resultCorners;
    std::vector<QPointF> m_templateFeaturePoints;
    std::vector<QPointF> m_templatePyramidFeaturePoints;
    std::vector<QPointF> m_searchFeaturePoints;
    double m_resultCenterX = 0.0;
    double m_resultCenterY = 0.0;
    double m_resultScore = 0.0;
    double m_resultAngle = 0.0;
    bool m_hasModel = false;
    bool m_hasResult = false;
};
