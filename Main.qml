import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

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
        onAccepted: matcher.loadSearchImage(selectedFile)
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
                onClicked: matcher.findMatch(minScoreSpin.value / 100,
                                             matchCountSpin.value,
                                             maxOverlapSpin.value / 100,
                                             coarseStrideSpin.value,
                                             subpixelCheck.checked)
            }

            Button {
                text: "Clear"
                onClicked: matcher.clearResult()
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

                    Image {
                        id: templateImage
                        anchors.fill: parent
                        source: matchingModel.templateImageSource
                        sourceSize.width: Math.max(1, width)
                        sourceSize.height: Math.max(1, height)
                        fillMode: Image.PreserveAspectFit
                        cache: false
                        asynchronous: false
                        smooth: true
                    }

                    Label {
                        anchors.centerIn: parent
                        visible: matchingModel.templateImageWidth <= 0 || templateImage.status === Image.Error
                        text: matchingModel.templateImageWidth <= 0 ? "No image 1" : "Image 1 display error"
                        color: "#cbd5e1"
                        font.pixelSize: 20
                    }

                    Rectangle {
                        visible: matchingModel.templateImageWidth > 0 && roiW > 0 && roiH > 0
                        x: imageToViewX(templateViewport, matchingModel.templateImageWidth, matchingModel.templateImageHeight, roiX)
                        y: imageToViewY(templateViewport, matchingModel.templateImageWidth, matchingModel.templateImageHeight, roiY)
                        width: imageToViewX(templateViewport, matchingModel.templateImageWidth, matchingModel.templateImageHeight, roiX + roiW) - x
                        height: imageToViewY(templateViewport, matchingModel.templateImageWidth, matchingModel.templateImageHeight, roiY + roiH) - y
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
                                  + " imageStatus=" + templateImage.status
                                  + " source=" + matchingModel.templateImageSource
                        }
                    }

                    MouseArea {
                        anchors.fill: parent
                        enabled: matchingModel.templateImageWidth > 0
                        onPressed: {
                            var imgX = viewToImageX(templateViewport, matchingModel.templateImageWidth, matchingModel.templateImageHeight, mouse.x)
                            var imgY = viewToImageY(templateViewport, matchingModel.templateImageWidth, matchingModel.templateImageHeight, mouse.y)
                            dragStartX = imgX
                            dragStartY = imgY
                            roiX = imgX
                            roiY = imgY
                            roiW = 0
                            roiH = 0
                            draggingRoi = true
                        }
                        onPositionChanged: {
                            if (!draggingRoi) {
                                return
                            }
                            var imgX = viewToImageX(templateViewport, matchingModel.templateImageWidth, matchingModel.templateImageHeight, mouse.x)
                            var imgY = viewToImageY(templateViewport, matchingModel.templateImageWidth, matchingModel.templateImageHeight, mouse.y)
                            roiX = Math.min(dragStartX, imgX)
                            roiY = Math.min(dragStartY, imgY)
                            roiW = Math.abs(imgX - dragStartX)
                            roiH = Math.abs(imgY - dragStartY)
                        }
                        onReleased: draggingRoi = false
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

                    Image {
                        id: searchImage
                        anchors.fill: parent
                        source: matchingModel.searchImageSource
                        sourceSize.width: Math.max(1, width)
                        sourceSize.height: Math.max(1, height)
                        fillMode: Image.PreserveAspectFit
                        cache: false
                        asynchronous: false
                        smooth: true
                    }

                    Label {
                        anchors.centerIn: parent
                        visible: matchingModel.searchImageWidth <= 0 || searchImage.status === Image.Error
                        text: matchingModel.searchImageWidth <= 0 ? "No image 2" : "Image 2 display error"
                        color: "#cbd5e1"
                        font.pixelSize: 20
                    }

                    Canvas {
                        id: resultCanvas
                        anchors.fill: parent
                        visible: matchingModel.hasResult
                        onPaint: {
                            var ctx = getContext("2d")
                            ctx.clearRect(0, 0, width, height)
                            if (!matchingModel.hasResult || matchingModel.resultCorners.length < 4) {
                                return
                            }

                            ctx.lineWidth = 2.5
                            ctx.strokeStyle = "#00d084"
                            ctx.fillStyle = "#2200d084"
                            ctx.beginPath()
                            for (var i = 0; i < matchingModel.resultCorners.length; ++i) {
                                var p = matchingModel.resultCorners[i]
                                var vx = imageToViewX(searchViewport, matchingModel.searchImageWidth, matchingModel.searchImageHeight, p.x)
                                var vy = imageToViewY(searchViewport, matchingModel.searchImageWidth, matchingModel.searchImageHeight, p.y)
                                if (i === 0) {
                                    ctx.moveTo(vx, vy)
                                } else {
                                    ctx.lineTo(vx, vy)
                                }
                            }
                            ctx.closePath()
                            ctx.fill()
                            ctx.stroke()

                            var cx = imageToViewX(searchViewport, matchingModel.searchImageWidth, matchingModel.searchImageHeight, matchingModel.resultCenterX)
                            var cy = imageToViewY(searchViewport, matchingModel.searchImageWidth, matchingModel.searchImageHeight, matchingModel.resultCenterY)
                            ctx.fillStyle = "#ff3b30"
                            ctx.beginPath()
                            ctx.arc(cx, cy, 4, 0, Math.PI * 2)
                            ctx.fill()
                        }

                        Connections {
                            target: matchingModel
                            function onResultChanged() { resultCanvas.requestPaint() }
                            function onSearchImageChanged() { resultCanvas.requestPaint() }
                        }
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
                                  + " imageStatus=" + searchImage.status
                                  + " source=" + matchingModel.searchImageSource
                        }
                    }
                }
            }
        }
    }
}
