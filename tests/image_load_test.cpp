#include <iostream>

#include <cstdlib>

#ifdef _WIN32
#include <windows.h>
#endif

#include <QGuiApplication>
#include <QImage>
#include <QSize>
#include <QString>
#include <QUrl>

#include "../matchingcontroller.h"
#include "../matchingimageprovider.h"
#include "../model/matchingmodel.h"

int main(int argc, char *argv[])
{
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    if (qEnvironmentVariableIsEmpty("QT_QUICK_BACKEND")) {
        qputenv("QT_QUICK_BACKEND", "software");
    }
    QGuiApplication app(argc, argv);

    const QString path = argc > 1
                             ? QString::fromLocal8Bit(argv[1])
                             : QStringLiteral("C:/Users/EDY/Pictures/p1.bmp");

    std::cout << "stage=load-qimage path=" << path.toStdString() << std::endl;

    QImage image(path);
    if (image.isNull()) {
        std::cerr << "QImage load failed\n";
        return 2;
    }

    std::cout << "qimage=" << image.width() << "x" << image.height()
              << " depth=" << image.depth()
              << " format=" << static_cast<int>(image.format())
              << " bytes=" << image.sizeInBytes()
              << std::endl;

    std::cout << "stage=construct-controller" << std::endl;
    MatchingImageProvider provider;
    MatchingModel model;
    MatchingController controller(&model, &provider);
    std::cout << "stage=load-template-controller" << std::endl;
    if (!controller.loadTemplateImage(QUrl::fromLocalFile(path))) {
        std::cerr << "controller load failed\n";
        return 3;
    }

    std::cout << "controllerImage=" << model.templateImageWidth() << "x" << model.templateImageHeight()
              << std::endl;

    std::cout << "stage=request-preview" << std::endl;
    QSize reported;
    QImage preview = provider.requestImage(QStringLiteral("template/1"), &reported, QSize(640, 640));
    std::cout << "providerReported=" << reported.width() << "x" << reported.height()
              << " preview=" << preview.width() << "x" << preview.height()
              << " bytes=" << preview.sizeInBytes()
              << std::endl;

    if (preview.isNull()) {
        std::cerr << "provider preview failed\n";
        return 4;
    }

    std::cout << "stage=request-full" << std::endl;
    QSize fullReported;
    QImage full = provider.requestImage(QStringLiteral("template/full"), &fullReported, QSize());
    std::cout << "providerFullReported=" << fullReported.width() << "x" << fullReported.height()
              << " full=" << full.width() << "x" << full.height()
              << " bytes=" << full.sizeInBytes()
              << std::endl;

    if (full.isNull() || full.width() != image.width() || full.height() != image.height()) {
        std::cerr << "provider full image failed\n";
        return 6;
    }

    if (argc > 5) {
        const double x = std::atof(argv[2]);
        const double y = std::atof(argv[3]);
        const double w = std::atof(argv[4]);
        const double h = std::atof(argv[5]);
        std::cout << "stage=create-model roi=(" << x << "," << y << "," << w << "," << h << ")" << std::endl;
        if (!controller.createModel(x, y, w, h, 4, 25.0, -45.0, 90.0, 2.0)) {
            std::cerr << "create model failed: " << model.status().toStdString() << '\n';
            return 5;
        }
        std::cout << "modelInfo=" << model.modelInfo().toStdString() << std::endl;
    }

    std::cout << "stage=done" << std::endl;
    return 0;
}
