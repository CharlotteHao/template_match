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
    if (id.startsWith(QStringLiteral("template/full"))) {
        image = m_templateFullImage.isNull() ? m_templatePreviewImage : m_templateFullImage;
    } else if (id.startsWith(QStringLiteral("template"))) {
        image = m_templatePreviewImage.isNull() ? m_templateFullImage : m_templatePreviewImage;
    } else if (id.startsWith(QStringLiteral("search/full"))) {
        image = m_searchFullImage.isNull() ? m_searchPreviewImage : m_searchFullImage;
    } else if (id.startsWith(QStringLiteral("search"))) {
        image = m_searchPreviewImage.isNull() ? m_searchFullImage : m_searchPreviewImage;
    }

    if (size) {
        *size = image.size();
    }
    return scaledIfRequested(image, requestedSize);
}

void MatchingImageProvider::setTemplateImage(const QImage &image)
{
    QMutexLocker locker(&m_mutex);
    m_templatePreviewImage = image;
    m_templateFullImage = image;
}

void MatchingImageProvider::setTemplateImages(const QImage &preview, const QImage &full)
{
    QMutexLocker locker(&m_mutex);
    m_templatePreviewImage = preview;
    m_templateFullImage = full;
}

void MatchingImageProvider::setSearchImage(const QImage &image)
{
    QMutexLocker locker(&m_mutex);
    m_searchPreviewImage = image;
    m_searchFullImage = image;
}

void MatchingImageProvider::setSearchImages(const QImage &preview, const QImage &full)
{
    QMutexLocker locker(&m_mutex);
    m_searchPreviewImage = preview;
    m_searchFullImage = full;
}

void MatchingImageProvider::clearTemplateImage()
{
    QMutexLocker locker(&m_mutex);
    m_templatePreviewImage = QImage();
    m_templateFullImage = QImage();
}

void MatchingImageProvider::clearSearchImage()
{
    QMutexLocker locker(&m_mutex);
    m_searchPreviewImage = QImage();
    m_searchFullImage = QImage();
}

QImage MatchingImageProvider::scaledIfRequested(const QImage &image, const QSize &requestedSize) const
{
    if (image.isNull() || !requestedSize.isValid() || requestedSize.isEmpty()) {
        return image;
    }

    return image.scaled(requestedSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
}
