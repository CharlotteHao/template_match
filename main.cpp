#include <QGuiApplication>
#include <QTimer>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <qqml.h>
#include <QUrl>

#ifdef _WIN32
#include <windows.h>
#endif

#include "matchingcontroller.h"
#include "matchingimageprovider.h"
#include "model/matchingmodel.h"
#include "view/imageviewer.h"

int main(int argc, char *argv[])
{
    if (qEnvironmentVariableIsEmpty("QT_QUICK_BACKEND")) {
        qputenv("QT_QUICK_BACKEND", "software");
    }

    QGuiApplication app(argc, argv);
    const QStringList arguments = QCoreApplication::arguments();
    const auto argumentValue = [&arguments](const QString &name) {
        const int index = arguments.indexOf(name);
        if (index < 0 || index + 1 >= arguments.size()) {
            return QString();
        }
        return arguments.at(index + 1);
    };
    const auto argumentValues = [&arguments](const QString &name, int count) {
        QStringList values;
        const int index = arguments.indexOf(name);
        if (index < 0 || index + count >= arguments.size()) {
            return values;
        }
        for (int i = 1; i <= count; ++i) {
            values.push_back(arguments.at(index + i));
        }
        return values;
    };

    const QStringList createRoi = argumentValues(QStringLiteral("--create-roi"), 4);
    const QStringList searchRoi = argumentValues(QStringLiteral("--search-roi"), 4);
    const bool autoFind = arguments.contains(QStringLiteral("--auto-find"));
    const bool autoTest = !createRoi.isEmpty() || !searchRoi.isEmpty() || autoFind;
#ifdef _WIN32
    if (autoTest || arguments.contains(QStringLiteral("--suppress-crash-dialogs"))) {
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    }
#endif

    auto *imageProvider = new MatchingImageProvider();
    MatchingModel matchingModel;
    MatchingController matcher(&matchingModel, imageProvider);
    qmlRegisterType<ImageViewer>("ShapeMatching", 1, 0, "ImageViewer");
    qmlRegisterType<ImageViewer>("ShapeMatching", 1, 0, "ImageInspectView");
    QQmlApplicationEngine engine;
    engine.addImageProvider(QStringLiteral("matching"), imageProvider);
    engine.rootContext()->setContextProperty("matcher", &matcher);
    engine.rootContext()->setContextProperty("matchingModel", &matchingModel);
    QObject::connect(
        &engine,
        &QQmlApplicationEngine::objectCreationFailed,
        &app,
        []() { QCoreApplication::exit(-1); },
        Qt::QueuedConnection);
    engine.loadFromModule("template_matching", "Main");

    const QString loadImage1 = argumentValue(QStringLiteral("--load1"));
    const QString loadImage2 = argumentValue(QStringLiteral("--load2"));
    if ((!loadImage1.isEmpty() || !loadImage2.isEmpty()) && !autoTest) {
        QTimer::singleShot(0, &matcher, [&matcher, loadImage1, loadImage2]() {
            if (!loadImage1.isEmpty()) {
                matcher.loadTemplateImage(QUrl::fromLocalFile(loadImage1));
            }
            if (!loadImage2.isEmpty()) {
                matcher.loadSearchImage(QUrl::fromLocalFile(loadImage2));
            }
        });
    }

    if (autoTest) {
        QTimer::singleShot(0, &matcher, [&matcher, loadImage1, loadImage2, createRoi, searchRoi, autoFind]() {
            bool ok = true;
            if (!loadImage1.isEmpty()) {
                ok = matcher.loadTemplateImage(QUrl::fromLocalFile(loadImage1)) && ok;
            }
            if (!loadImage2.isEmpty()) {
                ok = matcher.loadSearchImage(QUrl::fromLocalFile(loadImage2)) && ok;
            }
            if (ok && !createRoi.isEmpty()) {
                bool xOk = false;
                bool yOk = false;
                bool wOk = false;
                bool hOk = false;
                const double x = createRoi.at(0).toDouble(&xOk);
                const double y = createRoi.at(1).toDouble(&yOk);
                const double w = createRoi.at(2).toDouble(&wOk);
                const double h = createRoi.at(3).toDouble(&hOk);
                ok = xOk && yOk && wOk && hOk;
                if (ok) {
                    ok = matcher.createModel(x, y, w, h, 4, 25.0, -45.0, 90.0, 2.0);
                }
            }
            if (ok && autoFind) {
                if (!searchRoi.isEmpty()) {
                    bool xOk = false;
                    bool yOk = false;
                    bool wOk = false;
                    bool hOk = false;
                    const double x = searchRoi.at(0).toDouble(&xOk);
                    const double y = searchRoi.at(1).toDouble(&yOk);
                    const double w = searchRoi.at(2).toDouble(&wOk);
                    const double h = searchRoi.at(3).toDouble(&hOk);
                    ok = xOk && yOk && wOk && hOk;
                    if (ok) {
                        ok = matcher.findMatchInSearchRoi(0.62, 1, 0.45, 2, true, x, y, w, h);
                    }
                } else {
                    ok = matcher.findMatch(0.62, 1, 0.45, 2, true);
                }
            }
            QCoreApplication::exit(ok ? 0 : 10);
        });
    }

    const QString exitAfterMs = argumentValue(QStringLiteral("--exit-after-ms"));
    if (!exitAfterMs.isEmpty()) {
        bool ok = false;
        const int timeoutMs = exitAfterMs.toInt(&ok);
        if (ok && timeoutMs > 0) {
            QTimer::singleShot(timeoutMs, &app, &QCoreApplication::quit);
        }
    }

    return QGuiApplication::exec();
}
