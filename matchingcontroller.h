#pragma once

#include <memory>

#include <QObject>
#include <QUrl>

#include "algorithm/templatematchingalgorithm.h"
#include "matchingimageprovider.h"
#include "model/matchingmodel.h"

class MatchingController : public QObject
{
    Q_OBJECT

public:
    explicit MatchingController(MatchingModel *model,
                                MatchingImageProvider *imageProvider,
                                std::unique_ptr<TemplateMatchingAlgorithm> algorithm = nullptr,
                                QObject *parent = nullptr);

    Q_INVOKABLE bool loadTemplateImage(const QUrl &url);
    Q_INVOKABLE bool loadSearchImage(const QUrl &url);
    Q_INVOKABLE bool createModel(double x,
                                 double y,
                                 double width,
                                 double height,
                                 int pyramidLevels,
                                 double minContrast,
                                 double angleStart,
                                 double angleExtent,
                                 double angleStep);
    Q_INVOKABLE bool findMatch(double minScore,
                               int maxMatches,
                               double maxOverlap,
                               int coarseStride,
                               bool subpixel);
    Q_INVOKABLE bool findMatchInSearchRoi(double minScore,
                                          int maxMatches,
                                          double maxOverlap,
                                          int coarseStride,
                                          bool subpixel,
                                          double x,
                                          double y,
                                          double width,
                                          double height);
    Q_INVOKABLE void clearResult();

private:
    bool findMatchImpl(double minScore,
                       int maxMatches,
                       double maxOverlap,
                       int coarseStride,
                       bool subpixel,
                       const cv::Rect &searchRoi);

    MatchingModel *m_model = nullptr;
    MatchingImageProvider *m_imageProvider = nullptr;
    std::unique_ptr<TemplateMatchingAlgorithm> m_algorithm;
    int m_templateRevision = 0;
    int m_searchRevision = 0;
};
