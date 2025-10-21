#include <jni.h>
#include <android/asset_manager_jni.h>
#include <android/bitmap.h>
#include <string>
#include <fstream>
#include <android/log.h>
#include <opencv2/opencv.hpp>

#include "depth_estimation_core.h"

#define LOG_TAG "DepthEstimationJNI"
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_onnx_1android_MainActivity_depthEstimation(JNIEnv *env, jobject thiz, jobject bitmap, jobject assetManagerObj)
{
    try
    {
        AAssetManager *assetManager = AAssetManager_fromJava(env, assetManagerObj);
        if (!assetManager)
        {
            return env->NewStringUTF("Failed to get AAssetManager");
        }

        // 获取文件目录路径
        jclass contextClass = env->GetObjectClass(thiz);
        jmethodID getFilesDirMethod = env->GetMethodID(contextClass, "getFilesDir", "()Ljava/io/File;");
        jobject filesDirObj = env->CallObjectMethod(thiz, getFilesDirMethod);
        jclass fileClass = env->GetObjectClass(filesDirObj);
        jmethodID getPathMethod = env->GetMethodID(fileClass, "getPath", "()Ljava/lang/String;");
        jstring pathJStr = (jstring)env->CallObjectMethod(filesDirObj, getPathMethod);
        const char *pathCStr = env->GetStringUTFChars(pathJStr, nullptr);
        std::string filesDir(pathCStr);
        env->ReleaseStringUTFChars(pathJStr, pathCStr);

        // 获取缓存目录路径用于调试数据保存
        jmethodID getCacheDirMethod = env->GetMethodID(contextClass, "getCacheDir", "()Ljava/io/File;");
        jobject cacheDirObj = env->CallObjectMethod(thiz, getCacheDirMethod);
        jstring cachePathJStr = (jstring)env->CallObjectMethod(cacheDirObj, getPathMethod);
        const char *cachePathCStr = env->GetStringUTFChars(cachePathJStr, nullptr);
        std::string cacheDir(cachePathCStr);
        env->ReleaseStringUTFChars(cachePathJStr, cachePathCStr);

        std::string modelPath = filesDir + "/metrix3d.onnx";

        // 检查并复制模型文件
        std::ifstream modelCheck(modelPath, std::ios::in);
        if (!modelCheck)
        {
            bool success = copyAssetToFile(env, assetManager, "metrix3d.onnx", modelPath);
            if (!success)
            {
                return env->NewStringUTF("Failed to copy model from assets");
            }
        }
        modelCheck.close();

        // 将Bitmap转换为OpenCV Mat
        AndroidBitmapInfo info;
        void *pixels = nullptr;
        if (AndroidBitmap_getInfo(env, bitmap, &info) < 0)
        {
            return env->NewStringUTF("Failed to get bitmap info");
        }
        if (AndroidBitmap_lockPixels(env, bitmap, &pixels) < 0)
        {
            return env->NewStringUTF("Failed to lock bitmap pixels");
        }

        cv::Mat inputMat;
        if (info.format == ANDROID_BITMAP_FORMAT_RGBA_8888)
        {
            cv::Mat temp(info.height, info.width, CV_8UC4, pixels);
            temp.copyTo(inputMat);
        }
        else if (info.format == ANDROID_BITMAP_FORMAT_RGB_565)
        {
            cv::Mat temp(info.height, info.width, CV_8UC2, pixels);
            cv::cvtColor(temp, inputMat, cv::COLOR_BGR5652RGBA);
        }
        else
        {
            AndroidBitmap_unlockPixels(env, bitmap);
            LOGE("Unsupported bitmap format: %d", info.format);
            return env->NewStringUTF("Unsupported bitmap format");
        }
        AndroidBitmap_unlockPixels(env, bitmap);

        float centerDepth = estimateDepthFromMat(inputMat, modelPath, cacheDir);
        if (centerDepth < 0)
        {
            return env->NewStringUTF("Depth estimation failed");
        }

        char buf[64];
        snprintf(buf, sizeof(buf), "center=%.4f", centerDepth);
        return env->NewStringUTF(buf);
    }
    catch (const std::exception &e)
    {
        LOGE("JNI Exception: %s", e.what());
        return env->NewStringUTF(("Error: " + std::string(e.what())).c_str());
    }
    return env->NewStringUTF("Unknown error");
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_onnx_1android_MainActivity_releaseDepthModel(JNIEnv *env, jobject thiz)
{
    (void)env;
    (void)thiz;
    cleanupDepthModel();
}