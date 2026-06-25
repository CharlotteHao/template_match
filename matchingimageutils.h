#pragma once

#include <QImage>

#include <opencv2/core.hpp>

QImage makeDisplayPreview(const QImage &image);
cv::Mat qImageToBgr(const QImage &image);
