#ifndef DEPTH_ESTIMATION_CORE_H
#define DEPTH_ESTIMATION_CORE_H

#include <opencv2/opencv.hpp>
#include <string>

// 深度估计核心：从OpenCV Mat估计深度，返回中心点的深度值
float estimateDepthFromMat(const cv::Mat &inputMat, const std::string &modelPath, const std::string &cacheDir = "");

// 释放模型与环境资源（可在应用退出或不再需要推理时调用）
void cleanupDepthModel();

// 复制模型资产文件到内部存储
class AAssetManager;
struct _JNIEnv;
typedef _JNIEnv JNIEnv; // 前向声明以避免JNI头在核心中暴露
bool copyAssetToFile(JNIEnv *env, AAssetManager *mgr, const std::string &assetName, const std::string &destPath);

#endif // DEPTH_ESTIMATION_CORE_H