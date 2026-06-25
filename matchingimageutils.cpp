#include "matchingimageutils.h"

#include <QSize>

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace {
constexpr int kDisplayPreviewMaxSide = 1024;

bool isCompactGrayFormat(QImage::Format format)
{
    return format == QImage::Format_Grayscale8
           || format == QImage::Format_Indexed8
           || format == QImage::Format_Mono
           || format == QImage::Format_MonoLSB
           || format == QImage::Format_Alpha8;
}
}

QImage makeDisplayPreview(const QImage &image)
{
    if (image.isNull()) {
        return {};
    }

    QImage preview = image.convertToFormat(QImage::Format_RGBA8888);
    const int longestSide = std::max(image.width(), image.height());
    if (longestSide > kDisplayPreviewMaxSide) {
        const QSize targetSize = image.size().scaled(kDisplayPreviewMaxSide,
                                                     kDisplayPreviewMaxSide,
                                                     Qt::KeepAspectRatio);
        preview = preview.scaled(targetSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    }

    return preview;
}

cv::Mat qImageToBgr(const QImage &image)
{
    if (image.isNull()) {
        return {};
    }

    if (isCompactGrayFormat(image.format())) {
        const QImage gray = image.convertToFormat(QImage::Format_Grayscale8);
        cv::Mat grayMat(gray.height(),
                        gray.width(),
                        CV_8UC1,
                        const_cast<uchar *>(gray.constBits()),
                        gray.bytesPerLine());
        return grayMat.clone();
    }

    if (image.format() == QImage::Format_BGR888) {
        cv::Mat bgr(image.height(),
                    image.width(),
                    CV_8UC3,
                    const_cast<uchar *>(image.constBits()),
                    image.bytesPerLine());
        return bgr.clone();
    }

    if (image.format() == QImage::Format_RGB888) {
        cv::Mat rgb(image.height(),
                    image.width(),
                    CV_8UC3,
                    const_cast<uchar *>(image.constBits()),
                    image.bytesPerLine());
        cv::Mat bgr;
        cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
        return bgr.clone();
    }

    const QImage rgba = image.convertToFormat(QImage::Format_RGBA8888);
    cv::Mat rgbaMat(rgba.height(),
                    rgba.width(),
                    CV_8UC4,
                    const_cast<uchar *>(rgba.constBits()),
                    rgba.bytesPerLine());
    cv::Mat bgr;
    cv::cvtColor(rgbaMat, bgr, cv::COLOR_RGBA2BGR);
    return bgr.clone();
}
