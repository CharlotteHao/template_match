#pragma once

#include <QObject>
#include <QString>
#include <QVariantList>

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
    bool hasModel() const;
    bool hasResult() const;

    const cv::Mat &templateImage() const;
    const cv::Mat &searchImage() const;

    void setTemplateImage(const cv::Mat &image, const QString &source);
    void setSearchImage(const cv::Mat &image, const QString &source);
    void setStatus(const QString &status);
    void setModelInfo(const QString &modelInfo, bool hasModel);
    void clearModel();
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

private:
    QString m_templateImageSource;
    QString m_searchImageSource;
    cv::Mat m_templateImage;
    cv::Mat m_searchImage;
    QString m_status = QStringLiteral("加载图 1，框选模板后创建模型");
    QString m_modelInfo = QStringLiteral("尚未创建模板模型");
    QString m_resultInfo = QStringLiteral("尚未匹配");
    QVariantList m_resultCorners;
    double m_resultCenterX = 0.0;
    double m_resultCenterY = 0.0;
    double m_resultScore = 0.0;
    double m_resultAngle = 0.0;
    bool m_hasModel = false;
    bool m_hasResult = false;
};
