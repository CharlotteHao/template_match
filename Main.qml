import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts
import ShapeMatching 1.0

ApplicationWindow {
    id: root
    width: 1380
    height: 840
    visible: true
    title: "Shape-Based Matching"
    color: "#eef2f6"

    property real roiX: 0
    property real roiY: 0
    property real roiW: 0
    property real roiH: 0
    property bool draggingRoi: false
    property real dragStartX: 0
    property real dragStartY: 0
    property real searchRoiX: 0
    property real searchRoiY: 0
    property real searchRoiW: 0
    property real searchRoiH: 0
    property bool draggingSearchRoi: false
    property real searchDragStartX: 0
    property real searchDragStartY: 0
    property bool inspectMode: false

    function paintedRect(item, imageWidth, imageHeight) {
        if (imageWidth <= 0 || imageHeight <= 0 || item.width <= 0 || item.height <= 0) {
            return { x: 0, y: 0, width: item.width, height: item.height }
        }

        var imageRatio = imageWidth / imageHeight
        var itemRatio = item.width / item.height
        if (itemRatio > imageRatio) {
            var h1 = item.height
            var w1 = h1 * imageRatio
            return { x: (item.width - w1) / 2, y: 0, width: w1, height: h1 }
        }

        var w2 = item.width
        var h2 = w2 / imageRatio
        return { x: 0, y: (item.height - h2) / 2, width: w2, height: h2 }
    }

    function clamp(value, minValue, maxValue) {
        return Math.max(minValue, Math.min(maxValue, value))
    }

    function viewToImageX(item, imageWidth, imageHeight, x) {
        var r = paintedRect(item, imageWidth, imageHeight)
        return clamp((x - r.x) * imageWidth / r.width, 0, imageWidth)
    }

    function viewToImageY(item, imageWidth, imageHeight, y) {
        var r = paintedRect(item, imageWidth, imageHeight)
        return clamp((y - r.y) * imageHeight / r.height, 0, imageHeight)
    }

    function imageToViewX(item, imageWidth, imageHeight, x) {
        var r = paintedRect(item, imageWidth, imageHeight)
        return r.x + x * r.width / imageWidth
    }

    function imageToViewY(item, imageWidth, imageHeight, y) {
        var r = paintedRect(item, imageWidth, imageHeight)
        return r.y + y * r.height / imageHeight
    }

    FileDialog {
        id: templateDialog
        title: "Load image 1"
        nameFilters: ["Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)", "All files (*)"]
        onAccepted: {
            matcher.loadTemplateImage(selectedFile)
            roiX = 0
            roiY = 0
            roiW = 0
            roiH = 0
        }
    }

    FileDialog {
        id: searchDialog
        title: "Load image 2"
        nameFilters: ["Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)", "All files (*)"]
        onAccepted: {
            matcher.loadSearchImage(selectedFile)
            searchRoiX = 0
            searchRoiY = 0
            searchRoiW = 0
            searchRoiH = 0
        }
    }

    header: ToolBar {
        height: 54

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 14
            anchors.rightMargin: 14
            spacing: 10

            Button {
                text: "Load Image 1"
                onClicked: templateDialog.open()
            }

            Button {
                text: "Load Image 2"
                onClicked: searchDialog.open()
            }

            Button {
                text: "Create Model"
                enabled: matchingModel.templateImageWidth > 0 && roiW > 4 && roiH > 4
                onClicked: matcher.createModel(roiX, roiY, roiW, roiH,
                                               pyramidSpin.value,
                                               contrastSpin.value,
                                               angleStartSpin.value,
                                               angleExtentSpin.value,
                                               angleStepSpin.value)
            }

            Button {
                text: "Find"
                enabled: matchingModel.hasModel && matchingModel.searchImageWidth > 0
                onClicked: {
                    if (useSearchRoiCheck.checked && searchRoiW > 4 && searchRoiH > 4) {
                        matcher.findMatchInSearchRoi(minScoreSpin.value / 100,
                                                     matchCountSpin.value,
                                                     maxOverlapSpin.value / 100,
                                                     coarseStrideSpin.value,
                                                     subpixelCheck.checked,
                                                     searchRoiX,
                                                     searchRoiY,
                                                     searchRoiW,
                                                     searchRoiH)
                    } else {
                        matcher.findMatch(minScoreSpin.value / 100,
                                          matchCountSpin.value,
                                          maxOverlapSpin.value / 100,
                                          coarseStrideSpin.value,
                                          subpixelCheck.checked)
                    }
                }
            }

            Button {
                text: "Clear"
                onClicked: matcher.clearResult()
            }

            ToolButton {
                id: inspectButton
                text: "Inspect"
                checkable: true
                checked: root.inspectMode
                onToggled: root.inspectMode = checked
            }

            Label {
                text: matchingModel.status
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }
    }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 12

        ColumnLayout {
            Layout.fillHeight: true
            Layout.preferredWidth: 300
            Layout.minimumWidth: 280
            spacing: 10

            GroupBox {
                title: "Train"
                Layout.fillWidth: true

                GridLayout {
                    anchors.fill: parent
                    columns: 2
                    columnSpacing: 8
                    rowSpacing: 8

                    Label { text: "Pyramid" }
                    SpinBox { id: pyramidSpin; from: 1; to: 6; value: 4 }

                    Label { text: "Min contrast" }
                    SpinBox { id: contrastSpin; from: 1; to: 200; value: 25 }

                    Label { text: "Angle start" }
                    SpinBox { id: angleStartSpin; from: -180; to: 180; value: -45 }

                    Label { text: "Angle extent" }
                    SpinBox { id: angleExtentSpin; from: 0; to: 360; value: 90 }

                    Label { text: "Angle step" }
                    SpinBox { id: angleStepSpin; from: 1; to: 20; value: 2 }
                }
            }

            GroupBox {
                title: "Match"
                Layout.fillWidth: true

                GridLayout {
                    anchors.fill: parent
                    columns: 2
                    columnSpacing: 8
                    rowSpacing: 8

                    Label { text: "Min score" }
                    SpinBox {
                        id: minScoreSpin
                        from: 1
                        to: 99
                        value: 62
                        textFromValue: function(value) { return (value / 100).toFixed(2) }
                        valueFromText: function(text) { return Math.round(Number(text) * 100) }
                    }

                    Label { text: "Count" }
                    SpinBox { id: matchCountSpin; from: 1; to: 10; value: 1 }

                    Label { text: "Max overlap" }
                    SpinBox {
                        id: maxOverlapSpin
                        from: 0
                        to: 100
                        value: 45
                        textFromValue: function(value) { return (value / 100).toFixed(2) }
                        valueFromText: function(text) { return Math.round(Number(text) * 100) }
                    }

                    Label { text: "Coarse stride" }
                    SpinBox { id: coarseStrideSpin; from: 1; to: 6; value: 2 }

                    Label { text: "Subpixel" }
                    CheckBox { id: subpixelCheck; checked: true }

                    Label { text: "Search ROI" }
                    RowLayout {
                        CheckBox { id: useSearchRoiCheck; checked: false }
                        Button {
                            text: "Clear"
                            onClicked: {
                                searchRoiX = 0
                                searchRoiY = 0
                                searchRoiW = 0
                                searchRoiH = 0
                            }
                        }
                    }
                }
            }

            TextArea {
                Layout.fillWidth: true
                Layout.fillHeight: true
                readOnly: true
                wrapMode: Text.WordWrap
                text: matchingModel.modelInfo + "\n\n" + matchingModel.resultInfo
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 360
            color: "#ffffff"
            border.color: "#b9c3cf"
            radius: 6

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 10
                spacing: 8

                Label {
                    text: "Image 1: draw ROI for template"
                    font.bold: true
                }

                Item {
                    id: templateViewport
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true

                    Rectangle {
                        anchors.fill: parent
                        color: "#111827"
                    }

                    ImageInspectView {
                        id: templateViewer
                        anchors.fill: parent
                        model: matchingModel
                        imageRole: "template"
                        inspectMode: root.inspectMode
                        showFeatures: true
                        showPixelGrid: true
                    }

                    Label {
                        anchors.centerIn: parent
                        visible: matchingModel.templateImageWidth <= 0
                        text: "No image 1"
                        color: "#cbd5e1"
                        font.pixelSize: 20
                    }

                    Rectangle {
                        visible: matchingModel.templateImageWidth > 0 && roiW > 0 && roiH > 0
                        x: templateViewer.imageToViewX(roiX)
                        y: templateViewer.imageToViewY(roiY)
                        width: templateViewer.imageToViewX(roiX + roiW) - x
                        height: templateViewer.imageToViewY(roiY + roiH) - y
                        color: "#22ffb000"
                        border.color: "#ffb000"
                        border.width: 2
                    }

                    Rectangle {
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        height: debugTemplateText.implicitHeight + 10
                        color: "#aa000000"

                        Text {
                            id: debugTemplateText
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.leftMargin: 8
                            anchors.rightMargin: 8
                            color: "#e5e7eb"
                            font.pixelSize: 11
                            elide: Text.ElideRight
                            text: "backend=" + matchingModel.templateImageWidth + "x" + matchingModel.templateImageHeight
                                  + " zoom=" + templateViewer.zoom.toFixed(2)
                                  + " points=" + matchingModel.templateFeaturePointCount
                                  + " pyr=" + matchingModel.templatePyramidFeaturePointCount
                                  + (templateViewer.cursorInside ? " " + templateViewer.cursorPixelText : "")
                                  + " source=" + matchingModel.templateImageSource
                        }
                    }

                    MouseArea {
                        anchors.fill: parent
                        hoverEnabled: true
                        acceptedButtons: Qt.LeftButton | Qt.RightButton | Qt.MiddleButton
                        enabled: matchingModel.templateImageWidth > 0
                        property bool panning: false
                        property real lastX: 0
                        property real lastY: 0
                        onPressed: {
                            lastX = mouse.x
                            lastY = mouse.y
                            templateViewer.updateCursor(mouse.x, mouse.y)
                            panning = root.inspectMode || mouse.button === Qt.RightButton || mouse.button === Qt.MiddleButton
                            if (panning) {
                                draggingRoi = false
                                return
                            }
                            var img = templateViewer.viewToImage(mouse.x, mouse.y)
                            var imgX = img.x
                            var imgY = img.y
                            dragStartX = imgX
                            dragStartY = imgY
                            roiX = imgX
                            roiY = imgY
                            roiW = 0
                            roiH = 0
                            draggingRoi = true
                        }
                        onPositionChanged: {
                            templateViewer.updateCursor(mouse.x, mouse.y)
                            if (!draggingRoi) {
                                if (panning) {
                                    templateViewer.panBy(mouse.x - lastX, mouse.y - lastY)
                                    lastX = mouse.x
                                    lastY = mouse.y
                                }
                                return
                            }
                            var img = templateViewer.viewToImage(mouse.x, mouse.y)
                            var imgX = img.x
                            var imgY = img.y
                            roiX = Math.min(dragStartX, imgX)
                            roiY = Math.min(dragStartY, imgY)
                            roiW = Math.abs(imgX - dragStartX)
                            roiH = Math.abs(imgY - dragStartY)
                        }
                        onReleased: {
                            draggingRoi = false
                            panning = false
                        }
                        onCanceled: {
                            draggingRoi = false
                            panning = false
                        }
                        onExited: templateViewer.clearCursor()
                        onDoubleClicked: templateViewer.resetView()
                        onWheel: function(wheel) {
                            templateViewer.zoomAt(wheel.x, wheel.y, wheel.angleDelta.y > 0 ? 1.25 : 0.8)
                            templateViewer.updateCursor(wheel.x, wheel.y)
                            wheel.accepted = true
                        }
                    }
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 360
            color: "#ffffff"
            border.color: "#b9c3cf"
            radius: 6

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 10
                spacing: 8

                Label {
                    text: "Image 2: search target"
                    font.bold: true
                }

                Item {
                    id: searchViewport
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true

                    Rectangle {
                        anchors.fill: parent
                        color: "#111827"
                    }

                    ImageInspectView {
                        id: searchViewer
                        anchors.fill: parent
                        model: matchingModel
                        imageRole: "search"
                        inspectMode: root.inspectMode
                        showFeatures: true
                        showPixelGrid: true
                    }

                    Label {
                        anchors.centerIn: parent
                        visible: matchingModel.searchImageWidth <= 0
                        text: "No image 2"
                        color: "#cbd5e1"
                        font.pixelSize: 20
                    }

                    Rectangle {
                        visible: matchingModel.searchImageWidth > 0
                                 && useSearchRoiCheck.checked
                                 && searchRoiW > 0
                                 && searchRoiH > 0
                        x: searchViewer.imageToViewX(searchRoiX)
                        y: searchViewer.imageToViewY(searchRoiY)
                        width: searchViewer.imageToViewX(searchRoiX + searchRoiW) - x
                        height: searchViewer.imageToViewY(searchRoiY + searchRoiH) - y
                        color: "#2200a7ff"
                        border.color: "#00a7ff"
                        border.width: 2
                    }

                    Rectangle {
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        height: debugSearchText.implicitHeight + 10
                        color: "#aa000000"

                        Text {
                            id: debugSearchText
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.leftMargin: 8
                            anchors.rightMargin: 8
                            color: "#e5e7eb"
                            font.pixelSize: 11
                            elide: Text.ElideRight
                            text: "backend=" + matchingModel.searchImageWidth + "x" + matchingModel.searchImageHeight
                                  + " zoom=" + searchViewer.zoom.toFixed(2)
                                  + " points=" + matchingModel.searchFeaturePointCount
                                  + (useSearchRoiCheck.checked && searchRoiW > 0 && searchRoiH > 0
                                     ? " roi=" + Math.round(searchRoiX) + "," + Math.round(searchRoiY) + "," + Math.round(searchRoiW) + "x" + Math.round(searchRoiH)
                                     : "")
                                  + (searchViewer.cursorInside ? " " + searchViewer.cursorPixelText : "")
                                  + " source=" + matchingModel.searchImageSource
                        }
                    }

                    MouseArea {
                        anchors.fill: parent
                        hoverEnabled: true
                        acceptedButtons: Qt.LeftButton | Qt.RightButton | Qt.MiddleButton
                        enabled: matchingModel.searchImageWidth > 0
                        property bool panning: false
                        property real lastX: 0
                        property real lastY: 0
                        onPressed: {
                            lastX = mouse.x
                            lastY = mouse.y
                            searchViewer.updateCursor(mouse.x, mouse.y)
                            panning = root.inspectMode
                                      || mouse.button === Qt.RightButton
                                      || mouse.button === Qt.MiddleButton
                                      || !useSearchRoiCheck.checked
                            if (panning) {
                                draggingSearchRoi = false
                                return
                            }
                            var img = searchViewer.viewToImage(mouse.x, mouse.y)
                            searchDragStartX = img.x
                            searchDragStartY = img.y
                            searchRoiX = img.x
                            searchRoiY = img.y
                            searchRoiW = 0
                            searchRoiH = 0
                            draggingSearchRoi = true
                        }
                        onPositionChanged: {
                            searchViewer.updateCursor(mouse.x, mouse.y)
                            if (draggingSearchRoi) {
                                var img = searchViewer.viewToImage(mouse.x, mouse.y)
                                searchRoiX = Math.min(searchDragStartX, img.x)
                                searchRoiY = Math.min(searchDragStartY, img.y)
                                searchRoiW = Math.abs(img.x - searchDragStartX)
                                searchRoiH = Math.abs(img.y - searchDragStartY)
                                return
                            }
                            if (panning) {
                                searchViewer.panBy(mouse.x - lastX, mouse.y - lastY)
                                lastX = mouse.x
                                lastY = mouse.y
                            }
                        }
                        onReleased: {
                            panning = false
                            draggingSearchRoi = false
                        }
                        onCanceled: {
                            panning = false
                            draggingSearchRoi = false
                        }
                        onExited: searchViewer.clearCursor()
                        onDoubleClicked: searchViewer.resetView()
                        onWheel: function(wheel) {
                            searchViewer.zoomAt(wheel.x, wheel.y, wheel.angleDelta.y > 0 ? 1.25 : 0.8)
                            searchViewer.updateCursor(wheel.x, wheel.y)
                            wheel.accepted = true
                        }
                    }
                }
            }
        }
    }
}
