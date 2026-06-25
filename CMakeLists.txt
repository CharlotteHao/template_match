cmake_minimum_required(VERSION 3.16)

project(template_matching VERSION 0.1 LANGUAGES CXX)

set(OpenCV_DIR "D:/opencv4.8/build/x64/vc16/lib" CACHE PATH "OpenCV config directory")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(QT_QML_GENERATE_QMLLS_INI ON)

find_package(Qt6 REQUIRED COMPONENTS Quick QuickControls2)
find_package(OpenCV REQUIRED)

qt_standard_project_setup(REQUIRES 6.5)

qt_add_executable(apptemplate_matching
    main.cpp
    algorithm/templatematchingalgorithm.cpp
    algorithm/templatematchingalgorithm.h
    model/matchingmodel.cpp
    model/matchingmodel.h
    view/imageviewer.cpp
    view/imageviewer.h
    matchingimageutils.cpp
    matchingimageutils.h
    matchingimageprovider.cpp
    matchingimageprovider.h
    matchingcontroller.cpp
    matchingcontroller.h
    shapematcherengine.cpp
    shapematcherengine.h
)

qt_add_qml_module(apptemplate_matching
    URI template_matching
    QML_FILES
        Main.qml
)

# Qt for iOS sets MACOSX_BUNDLE_GUI_IDENTIFIER automatically since Qt 6.1.
# If you are developing for iOS or macOS you should consider setting an
# explicit, fixed bundle identifier manually though.
set_target_properties(apptemplate_matching PROPERTIES
#    MACOSX_BUNDLE_GUI_IDENTIFIER com.example.apptemplate_matching
    MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION}
    MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
    MACOSX_BUNDLE TRUE
    WIN32_EXECUTABLE TRUE
)

target_link_libraries(apptemplate_matching
    PRIVATE
        Qt6::Quick
        Qt6::QuickControls2
        ${OpenCV_LIBS}
)

target_include_directories(apptemplate_matching PRIVATE ${OpenCV_INCLUDE_DIRS})

if(MSVC)
    target_compile_options(apptemplate_matching PRIVATE /utf-8)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(OPENCV_WORLD_DLL "D:/opencv4.8/build/x64/vc16/bin/opencv_world480d.dll")
else()
    set(OPENCV_WORLD_DLL "D:/opencv4.8/build/x64/vc16/bin/opencv_world480.dll")
endif()

add_custom_command(TARGET apptemplate_matching POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${OPENCV_WORLD_DLL}"
        "$<TARGET_FILE_DIR:apptemplate_matching>"
)

add_executable(shape_matcher_test
    tests/shape_matcher_test.cpp
    shapematcherengine.cpp
    shapematcherengine.h
)

target_link_libraries(shape_matcher_test PRIVATE ${OpenCV_LIBS})
target_include_directories(shape_matcher_test PRIVATE ${OpenCV_INCLUDE_DIRS})

if(MSVC)
    target_compile_options(shape_matcher_test PRIVATE /utf-8)
endif()

add_executable(real_image_match_test
    tests/real_image_match_test.cpp
    shapematcherengine.cpp
    shapematcherengine.h
)

target_link_libraries(real_image_match_test PRIVATE ${OpenCV_LIBS})
target_include_directories(real_image_match_test PRIVATE ${OpenCV_INCLUDE_DIRS})

if(MSVC)
    target_compile_options(real_image_match_test PRIVATE /utf-8)
endif()

qt_add_executable(image_load_test
    tests/image_load_test.cpp
    algorithm/templatematchingalgorithm.cpp
    algorithm/templatematchingalgorithm.h
    model/matchingmodel.cpp
    model/matchingmodel.h
    matchingimageutils.cpp
    matchingimageutils.h
    matchingcontroller.cpp
    matchingcontroller.h
    matchingimageprovider.cpp
    matchingimageprovider.h
    shapematcherengine.cpp
    shapematcherengine.h
)

target_link_libraries(image_load_test PRIVATE
    Qt6::Quick
    ${OpenCV_LIBS}
)
target_include_directories(image_load_test PRIVATE ${OpenCV_INCLUDE_DIRS})

if(MSVC)
    target_compile_options(image_load_test PRIVATE /utf-8)
endif()

install(TARGETS apptemplate_matching
    BUNDLE DESTINATION .
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
