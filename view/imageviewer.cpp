#include "imageviewer.h"

#include <QBrush>
#include <QPainter>
#include <QPen>
#include <QVariantList>

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace {
const cv::Mat &emptyMat()
{
    static const cv::Mat mat;
    return mat;
}

const std::vector<QPointF> &emptyPointVector()
{
    static const std::vector<QPointF> points;
    return points;
}

QImage matToImage(const cv::Mat &mat)
{
    if (mat.empty()) {
        return {};
    }

    if (mat.type() == CV_8UC1) {
        return QImage(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_Grayscale8).copy();
    }

    if (mat.type() == CV_8UC3) {
        cv::Mat rgb;
        cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
        return QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888).copy();
    }

    if (mat.type() == CV_8UC4) {
        cv::Mat rgba;
        cv::cvtColor(mat, rgba, cv::COLOR_BGRA2RGBA);
        return QImage(rgba.data, rgba.cols, rgba.rows, static_cast<int>(rgba.step), QImage::Format_RGBA8888).copy();
    }

    cv::Mat normalized;
    cv::normalize(mat, normalized, 0, 255, cv::NORM_MINMAX);
    normalized.convertTo(normalized, CV_8U);
    return QImage(normalized.data,
                  normalized.cols,
                  normalized.rows,
                  static_cast<int>(normalized.step),
                  QImage::Format_Grayscale8)
        .copy();
}

double clampedZoom(double zoom)
{
    return std::clamp(zoom, 0.05, 128.0);
}
}

ImageViewer::ImageViewer(QQuickItem *parent)
    : QQuickPaintedItem(parent)
{
    setAntialiasing(false);
    setOpaquePainting(true);
}

void ImageViewer::paint(QPainter *painter)
{
    painter->fillRect(boundingRect(), QColor(17, 24, 39));
    rebuildImageCache();
    if (m_imageCache.isNull()) {
        return;
    }

    const QRectF rect = imageRect();
    const double scale = displayScale();
    const QRectF visibleTarget = rect.intersected(boundingRect().adjusted(-2.0, -2.0, 2.0, 2.0));
    if (visibleTarget.isEmpty()) {
        return;
    }

    const QSize size = currentImageSize();
    const QPointF imageTopLeft = viewToImagePoint(visibleTarget.topLeft());
    const QPointF imageBottomRight = viewToImagePoint(visibleTarget.bottomRight());
    const int x0 = std::clamp(static_cast<int>(std::floor(std::min(imageTopLeft.x(), imageBottomRight.x()))), 0, size.width());
    const int y0 = std::clamp(static_cast<int>(std::floor(std::min(imageTopLeft.y(), imageBottomRight.y()))), 0, size.height());
    const int x1 = std::clamp(static_cast<int>(std::ceil(std::max(imageTopLeft.x(), imageBottomRight.x()))), 0, size.width());
    const int y1 = std::clamp(static_cast<int>(std::ceil(std::max(imageTopLeft.y(), imageBottomRight.y()))), 0, size.height());
    if (x1 <= x0 || y1 <= y0) {
        return;
    }

    const QRectF sourceRect(x0, y0, x1 - x0, y1 - y0);
    const QPointF targetTopLeft = imageToViewPoint(QPointF(x0, y0));
    const QPointF targetBottomRight = imageToViewPoint(QPointF(x1, y1));
    const QRectF targetRect(targetTopLeft, targetBottomRight);
    painter->setRenderHint(QPainter::SmoothPixmapTransform, !m_inspectMode && scale < 4.0);
    painter->drawImage(targetRect, m_imageCache, sourceRect);

    paintPixelGrid(painter, scale, rect);
    paintCursorPixel(painter);
    paintResult(painter);
    paintFeaturePoints(painter);
}

QObject *ImageViewer::model() const
{
    return m_model;
}

void ImageViewer::setModel(QObject *model)
{
    if (m_model == model) {
        return;
    }

    if (m_model) {
        disconnect(m_model, nullptr, this, nullptr);
    }

    m_model = qobject_cast<MatchingModel *>(model);
    if (m_model) {
        connect(m_model, &MatchingModel::templateImageChanged, this, [this]() {
            if (m_imageRole == QStringLiteral("template")) {
                invalidateImage(true);
            } else {
                update();
            }
        });
        connect(m_model, &MatchingModel::searchImageChanged, this, [this]() {
            if (m_imageRole == QStringLiteral("search")) {
                invalidateImage(true);
            } else {
                update();
            }
        });
        connect(m_model, &MatchingModel::resultChanged, this, [this]() { update(); });
        connect(m_model, &MatchingModel::featurePointsChanged, this, [this]() { update(); });
    }

    invalidateImage(true);
    emit modelChanged();
}

QString ImageViewer::imageRole() const
{
    return m_imageRole;
}

void ImageViewer::setImageRole(const QString &role)
{
    const QString normalized = role == QStringLiteral("search") ? QStringLiteral("search") : QStringLiteral("template");
    if (m_imageRole == normalized) {
        return;
    }

    m_imageRole = normalized;
    invalidateImage(true);
    emit imageRoleChanged();
}

double ImageViewer::zoom() const
{
    return m_zoom;
}

void ImageViewer::setZoom(double zoom)
{
    const double nextZoom = clampedZoom(zoom);
    if (std::abs(m_zoom - nextZoom) < 1e-9) {
        return;
    }
    m_zoom = nextZoom;
    clampPan();
    update();
    emit viewChanged();
}

double ImageViewer::panX() const
{
    return m_panX;
}

void ImageViewer::setPanX(double panX)
{
    if (std::abs(m_panX - panX) < 1e-9) {
        return;
    }
    m_panX = panX;
    clampPan();
    update();
    emit viewChanged();
}

double ImageViewer::panY() const
{
    return m_panY;
}

void ImageViewer::setPanY(double panY)
{
    if (std::abs(m_panY - panY) < 1e-9) {
        return;
    }
    m_panY = panY;
    clampPan();
    update();
    emit viewChanged();
}

double ImageViewer::displayScale() const
{
    const QSize size = currentImageSize();
    if (size.isEmpty() || width() <= 0.0 || height() <= 0.0) {
        return 1.0;
    }

    const double fit = std::min(width() / static_cast<double>(size.width()),
                                height() / static_cast<double>(size.height()));
    return std::max(1e-6, fit * m_zoom);
}

bool ImageViewer::inspectMode() const
{
    return m_inspectMode;
}

void ImageViewer::setInspectMode(bool inspectMode)
{
    if (m_inspectMode == inspectMode) {
        return;
    }
    m_inspectMode = inspectMode;
    if (!m_inspectMode) {
        clearCursor();
    }
    update();
    emit inspectModeChanged();
}

bool ImageViewer::showFeatures() const
{
    return m_showFeatures;
}

void ImageViewer::setShowFeatures(bool showFeatures)
{
    if (m_showFeatures == showFeatures) {
        return;
    }
    m_showFeatures = showFeatures;
    update();
    emit showFeaturesChanged();
}

bool ImageViewer::showPixelGrid() const
{
    return m_showPixelGrid;
}

void ImageViewer::setShowPixelGrid(bool showPixelGrid)
{
    if (m_showPixelGrid == showPixelGrid) {
        return;
    }
    m_showPixelGrid = showPixelGrid;
    update();
    emit showPixelGridChanged();
}

bool ImageViewer::cursorInside() const
{
    return m_cursorInside;
}

int ImageViewer::cursorImageX() const
{
    return m_cursorImageX;
}

int ImageViewer::cursorImageY() const
{
    return m_cursorImageY;
}

QString ImageViewer::cursorPixelText() const
{
    return m_cursorPixelText;
}

QVariantMap ImageViewer::viewToImage(double x, double y) const
{
    const QSize size = currentImageSize();
    const QPointF point = viewToImagePoint(QPointF(x, y));
    const bool inside = point.x() >= 0.0 && point.y() >= 0.0
                        && point.x() <= size.width()
                        && point.y() <= size.height();

    QVariantMap map;
    map.insert(QStringLiteral("x"), std::clamp(point.x(), 0.0, static_cast<double>(std::max(0, size.width()))));
    map.insert(QStringLiteral("y"), std::clamp(point.y(), 0.0, static_cast<double>(std::max(0, size.height()))));
    map.insert(QStringLiteral("inside"), inside);
    return map;
}

void ImageViewer::updateCursor(double viewX, double viewY)
{
    const QSize size = currentImageSize();
    const QPointF point = viewToImagePoint(QPointF(viewX, viewY));
    const bool inside = !size.isEmpty()
                        && point.x() >= 0.0
                        && point.y() >= 0.0
                        && point.x() < size.width()
                        && point.y() < size.height();
    const int nextX = inside ? std::clamp(static_cast<int>(std::floor(point.x())), 0, size.width() - 1) : -1;
    const int nextY = inside ? std::clamp(static_cast<int>(std::floor(point.y())), 0, size.height() - 1) : -1;
    const QString nextText = inside ? pixelTextAt(nextX, nextY) : QString();

    if (m_cursorInside == inside
        && m_cursorImageX == nextX
        && m_cursorImageY == nextY
        && m_cursorPixelText == nextText) {
        return;
    }

    m_cursorInside = inside;
    m_cursorImageX = nextX;
    m_cursorImageY = nextY;
    m_cursorPixelText = nextText;
    update();
    emit cursorChanged();
}

void ImageViewer::clearCursor()
{
    if (!m_cursorInside && m_cursorImageX < 0 && m_cursorImageY < 0 && m_cursorPixelText.isEmpty()) {
        return;
    }

    m_cursorInside = false;
    m_cursorImageX = -1;
    m_cursorImageY = -1;
    m_cursorPixelText.clear();
    update();
    emit cursorChanged();
}

double ImageViewer::imageToViewX(double x) const
{
    return imageToViewPoint(QPointF(x, 0.0)).x();
}

double ImageViewer::imageToViewY(double y) const
{
    return imageToViewPoint(QPointF(0.0, y)).y();
}

void ImageViewer::zoomAt(double viewX, double viewY, double factor)
{
    if (factor <= 0.0 || currentImageSize().isEmpty()) {
        return;
    }

    const QPointF imagePoint = viewToImagePoint(QPointF(viewX, viewY));
    const double nextZoom = clampedZoom(m_zoom * factor);
    if (std::abs(m_zoom - nextZoom) < 1e-9) {
        return;
    }

    m_zoom = nextZoom;
    const double scale = displayScale();
    const QPointF base = baseOffset(scale);
    m_panX = viewX - base.x() - imagePoint.x() * scale;
    m_panY = viewY - base.y() - imagePoint.y() * scale;
    clampPan();
    update();
    emit viewChanged();
}

void ImageViewer::panBy(double dx, double dy)
{
    if (currentImageSize().isEmpty()) {
        return;
    }
    m_panX += dx;
    m_panY += dy;
    clampPan();
    update();
    emit viewChanged();
}

void ImageViewer::resetView()
{
    m_zoom = 1.0;
    m_panX = 0.0;
    m_panY = 0.0;
    update();
    emit viewChanged();
}

QSize ImageViewer::currentImageSize() const
{
    const cv::Mat &mat = currentMat();
    return QSize(mat.cols, mat.rows);
}

const cv::Mat &ImageViewer::currentMat() const
{
    if (!m_model) {
        return emptyMat();
    }
    if (m_imageRole == QStringLiteral("search")) {
        return m_model->searchImage();
    }
    return m_model->templateImage();
}

QPointF ImageViewer::baseOffset(double scale) const
{
    const QSize size = currentImageSize();
    return QPointF((width() - size.width() * scale) * 0.5,
                   (height() - size.height() * scale) * 0.5);
}

QRectF ImageViewer::imageRect() const
{
    const QSize size = currentImageSize();
    const double scale = displayScale();
    const QPointF base = baseOffset(scale);
    return QRectF(base.x() + m_panX,
                  base.y() + m_panY,
                  size.width() * scale,
                  size.height() * scale);
}

QPointF ImageViewer::viewToImagePoint(const QPointF &point) const
{
    const QRectF rect = imageRect();
    if (rect.width() <= 0.0 || rect.height() <= 0.0) {
        return {};
    }
    const QSize size = currentImageSize();
    return QPointF((point.x() - rect.x()) * size.width() / rect.width(),
                   (point.y() - rect.y()) * size.height() / rect.height());
}

QPointF ImageViewer::imageToViewPoint(const QPointF &point) const
{
    const QRectF rect = imageRect();
    const QSize size = currentImageSize();
    if (size.isEmpty()) {
        return {};
    }
    return QPointF(rect.x() + point.x() * rect.width() / size.width(),
                   rect.y() + point.y() * rect.height() / size.height());
}

void ImageViewer::clampPan()
{
    const QSize size = currentImageSize();
    if (size.isEmpty()) {
        m_panX = 0.0;
        m_panY = 0.0;
        return;
    }

    const double scale = displayScale();
    const QPointF base = baseOffset(scale);
    const double scaledWidth = size.width() * scale;
    const double scaledHeight = size.height() * scale;
    const double marginX = std::min(160.0, std::max(24.0, width() * 0.25));
    const double marginY = std::min(160.0, std::max(24.0, height() * 0.25));

    const auto clampAxis = [](double pan, double baseOffset, double viewSize, double imageSize, double margin) {
        const double left = baseOffset + pan;
        const double minLeft = std::min(0.0, viewSize - imageSize) - margin;
        const double maxLeft = margin;
        return std::clamp(left, minLeft, maxLeft) - baseOffset;
    };

    m_panX = clampAxis(m_panX, base.x(), width(), scaledWidth, marginX);
    m_panY = clampAxis(m_panY, base.y(), height(), scaledHeight, marginY);
}

void ImageViewer::invalidateImage(bool resetTransform)
{
    m_imageDirty = true;
    m_imageCache = {};
    clearCursor();
    if (resetTransform) {
        m_zoom = 1.0;
        m_panX = 0.0;
        m_panY = 0.0;
        emit viewChanged();
    }
    update();
}

void ImageViewer::rebuildImageCache() const
{
    if (!m_imageDirty) {
        return;
    }
    m_imageCache = matToImage(currentMat());
    m_imageDirty = false;
}

void ImageViewer::paintPixelGrid(QPainter *painter, double scale, const QRectF &rect)
{
    if (!m_showPixelGrid || scale < 8.0 || rect.isEmpty()) {
        return;
    }

    const QSize size = currentImageSize();
    const QPointF topLeft = viewToImagePoint(QPointF(0.0, 0.0));
    const QPointF bottomRight = viewToImagePoint(QPointF(width(), height()));
    const int x0 = std::clamp(static_cast<int>(std::floor(std::min(topLeft.x(), bottomRight.x()))), 0, size.width());
    const int x1 = std::clamp(static_cast<int>(std::ceil(std::max(topLeft.x(), bottomRight.x()))), 0, size.width());
    const int y0 = std::clamp(static_cast<int>(std::floor(std::min(topLeft.y(), bottomRight.y()))), 0, size.height());
    const int y1 = std::clamp(static_cast<int>(std::ceil(std::max(topLeft.y(), bottomRight.y()))), 0, size.height());

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, false);
    painter->setPen(QPen(QColor(255, 255, 255, 48), 1.0));
    for (int x = x0; x <= x1; ++x) {
        const double vx = rect.x() + x * scale;
        painter->drawLine(QPointF(vx, 0.0), QPointF(vx, height()));
    }
    for (int y = y0; y <= y1; ++y) {
        const double vy = rect.y() + y * scale;
        painter->drawLine(QPointF(0.0, vy), QPointF(width(), vy));
    }
    painter->restore();
}

void ImageViewer::paintCursorPixel(QPainter *painter)
{
    if (!m_inspectMode || !m_cursorInside || m_cursorImageX < 0 || m_cursorImageY < 0) {
        return;
    }

    const QPointF topLeft = imageToViewPoint(QPointF(m_cursorImageX, m_cursorImageY));
    const QPointF bottomRight = imageToViewPoint(QPointF(m_cursorImageX + 1, m_cursorImageY + 1));
    QRectF pixelRect(topLeft, bottomRight);
    pixelRect = pixelRect.normalized();
    if (pixelRect.isEmpty()) {
        return;
    }

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, false);
    painter->setBrush(Qt::NoBrush);
    painter->setPen(QPen(QColor(255, 59, 48), std::max(1.0, std::min(2.0, displayScale() * 0.12))));
    painter->drawRect(pixelRect.adjusted(0.5, 0.5, -0.5, -0.5));
    painter->restore();
}

void ImageViewer::paintResult(QPainter *painter)
{
    if (!m_model || m_imageRole != QStringLiteral("search") || !m_model->hasResult()) {
        return;
    }

    const QVariantList corners = m_model->resultCorners();
    if (corners.size() < 4) {
        return;
    }

    QPolygonF polygon;
    polygon.reserve(corners.size());
    for (const QVariant &value : corners) {
        const QVariantMap point = value.toMap();
        polygon.push_back(imageToViewPoint(QPointF(point.value(QStringLiteral("x")).toDouble(),
                                               point.value(QStringLiteral("y")).toDouble())));
    }

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, true);
    painter->setPen(QPen(QColor(0, 208, 132), 2.2));
    painter->setBrush(QColor(0, 208, 132, 32));
    painter->drawPolygon(polygon);

    const QPointF center = imageToViewPoint(QPointF(m_model->resultCenterX(), m_model->resultCenterY()));
    painter->setPen(QPen(QColor(255, 255, 255, 230), 1.0));
    painter->setBrush(QColor(255, 59, 48));
    painter->drawEllipse(center, 4.0, 4.0);
    painter->restore();
}

QString ImageViewer::pixelTextAt(int x, int y) const
{
    const cv::Mat &mat = currentMat();
    if (mat.empty() || x < 0 || y < 0 || x >= mat.cols || y >= mat.rows) {
        return {};
    }

    if (mat.type() == CV_8UC1) {
        const int gray = static_cast<int>(mat.at<uchar>(y, x));
        return QStringLiteral("x=%1 y=%2 gray=%3").arg(x).arg(y).arg(gray);
    }

    if (mat.type() == CV_8UC3) {
        const cv::Vec3b bgr = mat.at<cv::Vec3b>(y, x);
        return QStringLiteral("x=%1 y=%2 rgb=(%3,%4,%5)")
            .arg(x)
            .arg(y)
            .arg(static_cast<int>(bgr[2]))
            .arg(static_cast<int>(bgr[1]))
            .arg(static_cast<int>(bgr[0]));
    }

    if (mat.type() == CV_8UC4) {
        const cv::Vec4b bgra = mat.at<cv::Vec4b>(y, x);
        return QStringLiteral("x=%1 y=%2 rgba=(%3,%4,%5,%6)")
            .arg(x)
            .arg(y)
            .arg(static_cast<int>(bgra[2]))
            .arg(static_cast<int>(bgra[1]))
            .arg(static_cast<int>(bgra[0]))
            .arg(static_cast<int>(bgra[3]));
    }

    if (mat.depth() == CV_16U && mat.channels() == 1) {
        const int gray = static_cast<int>(mat.at<ushort>(y, x));
        return QStringLiteral("x=%1 y=%2 gray16=%3").arg(x).arg(y).arg(gray);
    }

    return QStringLiteral("x=%1 y=%2 type=%3").arg(x).arg(y).arg(mat.type());
}

void ImageViewer::paintFeaturePoints(QPainter *painter)
{
    if (!m_showFeatures || !m_model) {
        return;
    }

    const bool searchRole = m_imageRole == QStringLiteral("search");
    const std::vector<QPointF> &primaryPoints = searchRole
                                                    ? m_model->searchFeaturePoints()
                                                    : m_model->templateFeaturePoints();
    const std::vector<QPointF> &pyramidPoints = searchRole
                                                    ? emptyPointVector()
                                                    : m_model->templatePyramidFeaturePoints();
    if (primaryPoints.empty() && pyramidPoints.empty()) {
        return;
    }

    const auto paintPoints = [this, painter](const std::vector<QPointF> &points,
                                             const QColor &fill,
                                             double radius,
                                             int alpha) {
        if (points.empty()) {
            return;
        }
        const QRectF visibleRect(-radius * 2.0, -radius * 2.0, width() + radius * 4.0, height() + radius * 4.0);
        painter->setPen(QPen(QColor(0, 0, 0, alpha), 1.0));
        painter->setBrush(fill);
        for (const QPointF &point : points) {
            const QPointF viewPoint = imageToViewPoint(point);
            if (visibleRect.contains(viewPoint)) {
                painter->drawEllipse(viewPoint, radius, radius);
            }
        }
    };

    const double radius = displayScale() >= 8.0 ? 2.2 : 2.0;

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, true);
    if (!searchRole) {
        paintPoints(pyramidPoints, QColor(36, 119, 255, 185), std::max(1.5, radius - 0.4), 140);
    }
    paintPoints(primaryPoints,
                searchRole ? QColor(0, 208, 132) : QColor(255, 176, 0),
                radius,
                190);
    painter->restore();
}
