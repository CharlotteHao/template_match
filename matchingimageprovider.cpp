#include "matchingimageprovider.h"

#include <QMutexLocker>

MatchingImageProvider::MatchingImageProvider()
    : QQuickImageProvider(QQuickImageProvider::Image)
{
}

QImage MatchingImageProvider::requestImage(const QString &id, QSize *size, const QSize &requestedSize)
{
    QMutexLocker locker(&m_mutex);

    QImage image;
    if (id.startsWith(QStringLiteral("template"))) {
        image = m_templateImage;
    } else if (id.startsWith(QStringLiteral("search"))) {
        image = m_searchImage;
    }

    if (size) {
        *size = image.size();
    }
    return scaledIfRequested(image, requestedSize);
}

void MatchingImageProvider::setTemplateImage(const QImage &image)
{
    QMutexLocker locker(&m_mutex);
    m_templateImage = image;
}

void MatchingImageProvider::setSearchImage(const QImage &image)
{
    QMutexLocker locker(&m_mutex);
    m_searchImage = image;
}

void MatchingImageProvider::clearTemplateImage()
{
    QMutexLocker locker(&m_mutex);
    m_templateImage = QImage();
}

void MatchingImageProvider::clearSearchImage()
{
    QMutexLocker locker(&m_mutex);
    m_searchImage = QImage();
}

QImage MatchingImageProvider::scaledIfRequested(const QImage &image, const QSize &requestedSize) const
{
    if (image.isNull() || !requestedSize.isValid() || requestedSize.isEmpty()) {
        return image;
    }

    return image.scaled(requestedSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
}
