cmake_minimum_required(VERSION 3.22.1)

project("onnx_android")

include_directories(src/main/cpp/headers)

find_package(OpenCV 4.12 REQUIRED java)
find_library(ANDROID_CPP_LIB c++_shared REQUIRED)

add_library(
        onnxruntime-lib
        SHARED
        IMPORTED
)

set_target_properties(
        onnxruntime-lib
        PROPERTIES IMPORTED_LOCATION
        ${CMAKE_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}/libonnxruntime.so
)

add_library(image_classification SHARED
        image_classification.cpp)

target_link_libraries(image_classification
        jnigraphics
        log
        android
        onnxruntime-lib
        ${ANDROID_CPP_LIB})

target_include_directories(
        image_classification
        PRIVATE
        ${CMAKE_SOURCE_DIR}/onnxruntime_headers
)

add_library(depth_estimation SHARED
        depth_estimation_core.cpp
        depth_estimation_jni.cpp)

target_link_libraries(depth_estimation
        jnigraphics
        log
        android
        onnxruntime-lib
        ${OpenCV_LIBRARIES}
        ${ANDROID_CPP_LIB}
)

target_include_directories(
        depth_estimation
        PRIVATE
        ${CMAKE_SOURCE_DIR}/onnxruntime_headers
)

# 根据构建类型设置DEBUG宏
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_definitions(depth_estimation PRIVATE DEBUG)
    message(STATUS "Debug mode enabled - detailed logging and data saving will be active")
else()
    message(STATUS "Release mode - optimized for performance")
endif()