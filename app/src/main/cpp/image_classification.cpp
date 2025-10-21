#include <jni.h>
#include <string>
#include <vector>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <memory>

// ONNX Runtime C++ API
#include "onnxruntime_cxx_api.h"

// 必须包含：用于 AssetManager
#include <android/asset_manager_jni.h>  

// Android Bitmap 相关
#include <android/bitmap.h>

// 假设模型输入尺寸
constexpr int INPUT_BATCH = 1;
constexpr int INPUT_CHANNEL = 3;
constexpr int INPUT_HEIGHT = 224;
constexpr int INPUT_WIDTH = 224;
constexpr int INPUT_SIZE = INPUT_BATCH * INPUT_CHANNEL * INPUT_HEIGHT * INPUT_WIDTH;

// ImageNet 分类数
constexpr int NUM_CLASSES = 1000;

// 图像预处理：归一化参数 (mean, std)
const float image_mean[3] = {0.485f, 0.456f, 0.406f};
const float image_std[3] = {0.229f, 0.224f, 0.225f};

// 从 AssetManager 读取文本文件内容
std::vector<std::string> loadLabelsFromAsset(JNIEnv *env, AAssetManager* mgr, const std::string& assetName) {
    AAsset* asset = AAssetManager_open(mgr, assetName.c_str(), AASSET_MODE_BUFFER);
    if (!asset) {
        return {};
    }

    size_t length = AAsset_getLength(asset);
    const char* buffer = static_cast<const char*>(AAsset_getBuffer(asset));
    if (!buffer) {
        AAsset_close(asset);
        return {};
    }

    std::string content(buffer, length);
    AAsset_close(asset);

    std::vector<std::string> labels;
    std::istringstream stream(content);
    std::string line;
    while (std::getline(stream, line)) {
        // 移除行末的换行符和回车符
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty()) {
            labels.push_back(line);
        }
    }

    return labels;
}

// 辅助函数：从 AssetManager 拷贝文件到内部存储
bool copyAssetToFile(JNIEnv *env, AAssetManager* mgr, const std::string& assetName, const std::string& destPath) {
    AAsset* asset = AAssetManager_open(mgr, assetName.c_str(), AASSET_MODE_BUFFER);
    if (!asset) {
        return false;
    }

    size_t length = AAsset_getLength(asset);
    const void* buffer = AAsset_getBuffer(asset);
    if (!buffer) {
        AAsset_close(asset);
        return false;
    }

    std::ofstream outFile(destPath, std::ios::binary);
    if (!outFile) {
        AAsset_close(asset);
        return false;
    }

    outFile.write(static_cast<const char*>(buffer), length);
    outFile.close();
    AAsset_close(asset);

    return true;
}

// 将 Bitmap 转换为模型输入所需的 float 数组
bool preprocessBitmap(JNIEnv *env, jobject bitmap, std::vector<float>& input_tensor_values) {
    AndroidBitmapInfo info;
    void* pixels = nullptr;

    // 获取 Bitmap 信息
    if (AndroidBitmap_getInfo(env, bitmap, &info) < 0) {
        return false;
    }

    // 锁定像素以获取指针
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) < 0) {
        return false;
    }

    uint32_t* rgba = static_cast<uint32_t*>(pixels);
    int width = info.width;
    int height = info.height;

    // 计算缩放比例（中心裁剪或填充缩放）
    float scale = std::min(static_cast<float>(width) / INPUT_WIDTH, static_cast<float>(height) / INPUT_HEIGHT);
    int newWidth = static_cast<int>(width / scale);
    int newHeight = static_cast<int>(height / scale);
    int offsetX = (newWidth - INPUT_WIDTH) / 2;
    int offsetY = (newHeight - INPUT_HEIGHT) / 2;

    // 预处理图像
    for (int c = 0; c < INPUT_CHANNEL; ++c) { // C
        for (int h = 0; h < INPUT_HEIGHT; ++h) { // H
            for (int w = 0; w < INPUT_WIDTH; ++w) { // W
                int srcX = static_cast<int>(offsetX + w * scale);
                int srcY = static_cast<int>(offsetY + h * scale);

                if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
                    uint32_t pixel = rgba[srcY * width + srcX];
                    float value;

                    if (c == 0) { // R
                        value = ((pixel >> 16) & 0xFF) / 255.0f;
                    } else if (c == 1) { // G
                        value = ((pixel >> 8) & 0xFF) / 255.0f;
                    } else { // B
                        value = (pixel & 0xFF) / 255.0f;
                    }

                    int index = c * INPUT_HEIGHT * INPUT_WIDTH + h * INPUT_WIDTH + w;
                    input_tensor_values[index] = (value - image_mean[c]) / image_std[c];
                } else {
                    // 如果超出范围，填 0
                    int index = c * INPUT_HEIGHT * INPUT_WIDTH + h * INPUT_WIDTH + w;
                    input_tensor_values[index] = -image_mean[c] / image_std[c]; // 归一化后的 0
                }
            }
        }
    }

    // 解锁像素
    AndroidBitmap_unlockPixels(env, bitmap);
    return true;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_onnx_1android_MainActivity_classification(JNIEnv *env, jobject thiz, jobject bitmap, jobject assetManagerObj) {
    try {
        // 1. 直接将 jobject 转换为 AAssetManager*
        AAssetManager* assetManager = AAssetManager_fromJava(env, assetManagerObj);
        if (!assetManager) {
            return env->NewStringUTF("Failed to get AAssetManager");
        }

        // 2. 获取应用内部存储路径（用于存放模型文件和标签文件）
        jclass contextClass = env->GetObjectClass(thiz);
        jmethodID getFilesDirMethod = env->GetMethodID(contextClass, "getFilesDir", "()Ljava/io/File;");
        jobject filesDirObj = env->CallObjectMethod(thiz, getFilesDirMethod);
        jclass fileClass = env->GetObjectClass(filesDirObj);
        jmethodID getPathMethod = env->GetMethodID(fileClass, "getPath", "()Ljava/lang/String;");
        jstring pathJStr = (jstring)env->CallObjectMethod(filesDirObj, getPathMethod);
        const char* pathCStr = env->GetStringUTFChars(pathJStr, nullptr);
        std::string filesDir(pathCStr);
        env->ReleaseStringUTFChars(pathJStr, pathCStr);

        // 目标模型路径和标签路径
        std::string modelPath = filesDir + "/mobilenetv2-7.onnx";
        std::string labelsPath = filesDir + "/categories_output.txt";

        // 3. 检查模型是否已存在，若不存在则从 assets 拷贝
        std::ifstream modelCheck(modelPath, std::ios::in);
        if (!modelCheck) {
            bool success = copyAssetToFile(env, assetManager, "mobilenetv2-7.onnx", modelPath);
            if (!success) {
                return env->NewStringUTF("Failed to copy model from assets");
            }
        }
        modelCheck.close();

        // 4. 检查标签文件是否已存在，若不存在则从 assets 拷贝
        std::ifstream labelsCheck(labelsPath, std::ios::in);
        if (!labelsCheck) {
            bool success = copyAssetToFile(env, assetManager, "categories_output.txt", labelsPath);
            if (!success) {
                return env->NewStringUTF("Failed to copy labels from assets");
            }
        }
        labelsCheck.close();

        // 5. 加载标签
        std::vector<std::string> labels = loadLabelsFromAsset(env, assetManager, "categories_output.txt");
        if (labels.size() != NUM_CLASSES) {
            // 如果从 assets 加载失败，尝试从文件系统加载
            std::ifstream labelsFile(labelsPath);
            if (labelsFile.is_open()) {
                labels.clear();
                std::string line;
                while (std::getline(labelsFile, line)) {
                    if (!line.empty() && line.back() == '\r') {
                        line.pop_back();
                    }
                    if (!line.empty()) {
                        labels.push_back(line);
                    }
                }
                labelsFile.close();
            }

            if (labels.size() != NUM_CLASSES) {
                return env->NewStringUTF(("Failed to load labels, expected " + std::to_string(NUM_CLASSES) + " labels, got " + std::to_string(labels.size())).c_str());
            }
        }

        // 6. 预处理 Bitmap
        std::vector<float> input_tensor_values(INPUT_SIZE, 0.0f); // 初始化为 0
        if (!preprocessBitmap(env, bitmap, input_tensor_values)) {
            return env->NewStringUTF("Failed to preprocess bitmap");
        }

        // 7. 创建 ONNX Runtime 环境
        Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "MobileNetV2");

        // 8. 设置会话选项
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetInterOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // 9. 创建会话（从文件路径加载）
        Ort::Session session(ort_env, modelPath.c_str(), session_options);

        // 10. 获取输入/输出信息
        Ort::AllocatorWithDefaultOptions allocator;
        Ort::TypeInfo input_type_info = session.GetInputTypeInfo(0);
        auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> input_shape = input_tensor_info.GetShape();

        // 验证输入形状
        if (input_shape.size() != 4 ||
            input_shape[0] != 1 ||
            input_shape[1] != 3 ||
            input_shape[2] != 224 ||
            input_shape[3] != 224) {
            return env->NewStringUTF("Invalid input shape");
        }

        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor(
                memory_info,
                input_tensor_values.data(),
                input_tensor_values.size() * sizeof(float),
                input_shape.data(),
                input_shape.size(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
        );

        // 11. 推理
        const char* input_names[] = { "data" };   // ⚠️ 确认你的模型输入名！
        const char* output_names[] = { "mobilenetv20_output_flatten0_reshape0" }; // ⚠️ 确认你的模型输出名！

        auto output_tensors = session.Run(
                Ort::RunOptions{nullptr},
                input_names,
                &input_tensor,
                1,
                output_names,
                1
        );

        // 12. 获取输出并找最大类别
        float* floatarr = output_tensors[0].GetTensorMutableData<float>();

        // 找到最大概率和对应的索引
        int top_class = 0;
        float max_prob = floatarr[0];
        for (int i = 1; i < NUM_CLASSES; ++i) {
            if (floatarr[i] > max_prob) {
                max_prob = floatarr[i];
                top_class = i;
            }
        }

        // Softmax 计算概率
        float sum_exp = 0.0f;
        for (int i = 0; i < NUM_CLASSES; ++i) {
            sum_exp += std::exp(floatarr[i]);
        }
        float prob = std::exp(max_prob) / sum_exp;

        // 获取对应的标签名称
        std::string top_label = "Unknown";
        if (top_class >= 0 && top_class < static_cast<int>(labels.size())) {
            top_label = labels[top_class];
        } else {
            top_label = "Index out of bounds: " + std::to_string(top_class);
        }

        std::string result = "Top class: " + std::to_string(top_class) +
                             ", Label: " + top_label +
                             ", Probability: " + std::to_string(prob * 100.0f) + "%";

        return env->NewStringUTF(result.c_str());

    } catch (const Ort::Exception& e) {
        return env->NewStringUTF(("ONNX Runtime Error: " + std::string(e.what())).c_str());
    } catch (const std::exception& e) {
        return env->NewStringUTF(("Error: " + std::string(e.what())).c_str());
    }

    return env->NewStringUTF("Unknown error");
}