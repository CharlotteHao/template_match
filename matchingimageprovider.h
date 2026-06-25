#pragma once

#include <QImage>
#include <QMutex>
#include <QQuickImageProvider>

class MatchingImageProvider : public QQuickImageProvider
{
public:
    MatchingImageProvider();

    QImage requestImage(const QString &id, QSize *size, const QSize &requestedSize) override;

    void setTemplateImage(const QImage &image);
    void setSearchImage(const QImage &image);
    void clearTemplateImage();
    void clearSearchImage();

private:
    QImage scaledIfRequested(const QImage &image, const QSize &requestedSize) const;

    mutable QMutex m_mutex;
    QImage m_templateImage;
    QImage m_searchImage;
};
