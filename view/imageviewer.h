#pragma once

#include <QImage>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QString>
#include <QVariantMap>

#include "../model/matchingmodel.h"

class ImageViewer : public QQuickPaintedItem
{
    Q_OBJECT
    Q_PROPERTY(QObject *model READ model WRITE setModel NOTIFY modelChanged)
    Q_PROPERTY(QString imageRole READ imageRole WRITE setImageRole NOTIFY imageRoleChanged)
    Q_PROPERTY(double zoom READ zoom WRITE setZoom NOTIFY viewChanged)
    Q_PROPERTY(double panX READ panX WRITE setPanX NOTIFY viewChanged)
    Q_PROPERTY(double panY READ panY WRITE setPanY NOTIFY viewChanged)
    Q_PROPERTY(double displayScale READ displayScale NOTIFY viewChanged)
    Q_PROPERTY(bool inspectMode READ inspectMode WRITE setInspectMode NOTIFY inspectModeChanged)
    Q_PROPERTY(bool showFeatures READ showFeatures WRITE setShowFeatures NOTIFY showFeaturesChanged)
    Q_PROPERTY(bool showPixelGrid READ showPixelGrid WRITE setShowPixelGrid NOTIFY showPixelGridChanged)
    Q_PROPERTY(bool cursorInside READ cursorInside NOTIFY cursorChanged)
    Q_PROPERTY(int cursorImageX READ cursorImageX NOTIFY cursorChanged)
    Q_PROPERTY(int cursorImageY READ cursorImageY NOTIFY cursorChanged)
    Q_PROPERTY(QString cursorPixelText READ cursorPixelText NOTIFY cursorChanged)

public:
    explicit ImageViewer(QQuickItem *parent = nullptr);

    void paint(QPainter *painter) override;

    QObject *model() const;
    void setModel(QObject *model);

    QString imageRole() const;
    void setImageRole(const QString &role);

    double zoom() const;
    void setZoom(double zoom);

    double panX() const;
    void setPanX(double panX);

    double panY() const;
    void setPanY(double panY);

    double displayScale() const;

    bool inspectMode() const;
    void setInspectMode(bool inspectMode);

    bool showFeatures() const;
    void setShowFeatures(bool showFeatures);

    bool showPixelGrid() const;
    void setShowPixelGrid(bool showPixelGrid);

    bool cursorInside() const;
    int cursorImageX() const;
    int cursorImageY() const;
    QString cursorPixelText() const;

    Q_INVOKABLE QVariantMap viewToImage(double x, double y) const;
    Q_INVOKABLE void updateCursor(double viewX, double viewY);
    Q_INVOKABLE void clearCursor();
    Q_INVOKABLE double imageToViewX(double x) const;
    Q_INVOKABLE double imageToViewY(double y) const;
    Q_INVOKABLE void zoomAt(double viewX, double viewY, double factor);
    Q_INVOKABLE void panBy(double dx, double dy);
    Q_INVOKABLE void resetView();

signals:
    void modelChanged();
    void imageRoleChanged();
    void viewChanged();
    void inspectModeChanged();
    void showFeaturesChanged();
    void showPixelGridChanged();
    void cursorChanged();

private:
    QSize currentImageSize() const;
    const cv::Mat &currentMat() const;
    QPointF baseOffset(double scale) const;
    QRectF imageRect() const;
    QPointF viewToImagePoint(const QPointF &point) const;
    QPointF imageToViewPoint(const QPointF &point) const;
    void clampPan();
    void invalidateImage(bool resetTransform);
    void rebuildImageCache() const;
    void paintPixelGrid(QPainter *painter, double scale, const QRectF &rect);
    void paintCursorPixel(QPainter *painter);
    void paintResult(QPainter *painter);
    void paintFeaturePoints(QPainter *painter);
    QString pixelTextAt(int x, int y) const;

    QPointer<MatchingModel> m_model;
    QString m_imageRole = QStringLiteral("template");
    double m_zoom = 1.0;
    double m_panX = 0.0;
    double m_panY = 0.0;
    bool m_inspectMode = false;
    bool m_showFeatures = true;
    bool m_showPixelGrid = true;
    bool m_cursorInside = false;
    int m_cursorImageX = -1;
    int m_cursorImageY = -1;
    QString m_cursorPixelText;
    mutable bool m_imageDirty = true;
    mutable QImage m_imageCache;
};
