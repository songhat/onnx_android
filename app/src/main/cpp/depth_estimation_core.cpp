#include "depth_estimation_core.h"
#include <android/log.h>
#include <android/asset_manager_jni.h>
#include <onnxruntime_cxx_api.h>
#include <thread>
#include <mutex>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <chrono>

#define LOG_TAG "DepthCore"
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

constexpr int INPUT_BATCH = 1;
constexpr int INPUT_CHANNEL = 3;
constexpr int MAX_INPUT_WIDTH = 320;
constexpr int MAX_INPUT_HEIGHT = 320;

struct StepTimer
{
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point start;
    const char *name;
    StepTimer(const char *n) : start(Clock::now()), name(n) {}
    ~StepTimer()
    {
#ifdef DEBUG
        auto end = Clock::now();
        auto ms = std::chrono::duration<double, std::milli>(end - start).count();
        LOGD("TIMER %s: %.3f ms", name, ms);
#endif
    }
};
static double NowMs() { return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count(); }

class OnnxModelManager
{
private:
    static std::unique_ptr<OnnxModelManager> instance;
    static std::mutex mutex;
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    std::string current_model;
    bool initialized = false;
    std::vector<float> input_cache;
    size_t cache_elems = 0;
    std::vector<int64_t> input_shape;
    OnnxModelManager() = default;

public:
    static OnnxModelManager &get()
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!instance)
            instance.reset(new OnnxModelManager());
        return *instance;
    }
    bool init(const std::string &modelPath)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (initialized && current_model == modelPath)
            return true;
        try
        {
            LOGD("Init model: %s", modelPath.c_str());
            Ort::SessionOptions so;
            int32_t cpu_cores = 4;
            try
            {
                unsigned int cores = std::thread::hardware_concurrency();
                if (cores > 0)
                    cpu_cores = (int32_t)cores;
            }
            catch (...)
            {
            }
            env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "DepthCore");
            int safe_threads = std::min(cpu_cores, 4);
            so.SetIntraOpNumThreads(safe_threads);
            so.SetInterOpNumThreads(1);
            so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            so.EnableMemPattern();
            so.EnableCpuMemArena();
            so.AddConfigEntry("session.force_spinning_stop", "1");
            so.AddConfigEntry("session.use_env_allocators", "1");
            so.AddConfigEntry("session.set_denormal_as_zero", "1");
            so.AddConfigEntry("optimization.enable_gelu_approximation", "1");
            // 移除NNAPI：仅使用CPU执行提供器，保持简化与兼容性
            double t0 = NowMs();
            session = std::make_unique<Ort::Session>(*env, modelPath.c_str(), so);
            LOGD("Model load ms=%.3f", NowMs() - t0);
            current_model = modelPath;
            initialized = true;
            return true;
        }
        catch (const Ort::Exception &e)
        {
            LOGE("Init failed: %s", e.what());
            initialized = false;
            return false;
        }
    }
    std::vector<float> &getInputCache(int64_t h, int64_t w)
    {
        size_t need = (size_t)3 * h * w;
        if (cache_elems != need)
        {
            input_cache.resize(need);
            input_shape = {1, 3, h, w};
            cache_elems = need;
            LOGD("Resize input cache %zu", need);
        }
        return input_cache;
    }
    Ort::Session *getSession() { return initialized ? session.get() : nullptr; }
    void freeResources()
    {
        std::lock_guard<std::mutex> lock(mutex);
        session.reset();
        env.reset();
        input_cache.clear();
        cache_elems = 0;
        input_shape.clear();
        current_model.clear();
        initialized = false;
        LOGD("Model resources released");
    }
};
std::unique_ptr<OnnxModelManager> OnnxModelManager::instance = nullptr;
std::mutex OnnxModelManager::mutex;

static void CenterCrop(uint32_t *src, int sw, int sh, std::vector<uint32_t> &dst, int &cw, int &ch)
{
    cw = (sw >= MAX_INPUT_WIDTH) ? MAX_INPUT_WIDTH : sw;
    ch = (sh >= MAX_INPUT_HEIGHT) ? MAX_INPUT_HEIGHT : sh;
    int sx = (sw - cw) / 2;
    int sy = (sh - ch) / 2;
    dst.resize(cw * ch);
    for (int y = 0; y < ch; ++y)
    {
        for (int x = 0; x < cw; ++x)
        {
            int sidx = (sy + y) * sw + (sx + x);
            dst[y * cw + x] = src[sidx];
        }
    }
}
static void BitmapToTensor(uint32_t *rgba, int h, int w, std::vector<float> &out)
{
    StepTimer t("BitmapToTensor");
    size_t stride = (size_t)h * w;
    float *r = out.data();
    float *g = r + stride;
    float *b = g + stride;
    const uint32_t *p = rgba;
    for (size_t i = 0; i < stride; ++i, ++p)
    {
        uint32_t px = *p;
        r[i] = (float)((px >> 16) & 0xFF);
        g[i] = (float)((px >> 8) & 0xFF);
        b[i] = (float)(px & 0xFF);
    }
}

static bool SaveDepthAsNpy(const std::string &filePath, const float *data, size_t count, const std::vector<int64_t> &shape)
{
    std::ofstream f(filePath, std::ios::binary);
    if (!f)
    {
        LOGE("npy open fail %s", filePath.c_str());
        return false;
    }
    std::ostringstream oss;
    oss << "(";
    for (size_t i = 0; i < shape.size(); ++i)
    {
        oss << shape[i];
        if (i + 1 < shape.size())
            oss << ", ";
    }
    if (shape.size() == 1)
        oss << ",";
    oss << ")";
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': " + oss.str() + ", }";
    std::string hc = dict;
    while ((10 + hc.size() + 1) % 64 != 0)
        hc.push_back(' ');
    hc.push_back('\n');
    uint16_t hlen = (uint16_t)hc.size();
    std::string header;
    header.append("\x93NUMPY");
    header.push_back('\x01');
    header.push_back('\x00');
    header.push_back((char)(hlen & 0xFF));
    header.push_back((char)((hlen >> 8) & 0xFF));
    header.append(hc);
    f.write(header.data(), header.size());
    f.write(reinterpret_cast<const char *>(data), count * sizeof(float));
    f.close();
    LOGD("Saved npy %s", filePath.c_str());
    return true;
}

static bool SaveDepthWithOpenCV(const std::string &base, const float *depth, size_t count, int64_t h, int64_t w, const std::vector<int64_t> &shape, float vmin, float vmax)
{
    if (!depth || h <= 0 || w <= 0 || (size_t)(h * w) > count)
        return false;
    std::vector<size_t> strides(shape.size(), 1);
    if (shape.size() >= 2)
    {
        for (int i = (int)shape.size() - 2; i >= 0; --i)
            strides[i] = strides[i + 1] * (size_t)shape[i + 1];
    }
    size_t n = 0, c = 0;
    cv::Mat d32(h, w, CV_32F);
    for (int64_t y = 0; y < h; ++y)
    {
        float *row = d32.ptr<float>((int)y);
        for (int64_t x = 0; x < w; ++x)
        {
            size_t idx;
            if (shape.size() == 4)
                idx = n * strides[0] + c * strides[1] + (size_t)y * strides[2] + (size_t)x;
            else if (shape.size() == 3)
                idx = n * strides[0] + (size_t)y * strides[1] + (size_t)x;
            else
                idx = (size_t)y * (size_t)w + (size_t)x;
            row[x] = (idx < count) ? depth[idx] : vmin;
        }
    }
    float range = vmax - vmin;
    if (range < 1e-6f)
        range = 1.f;
    cv::Mat d8;
    d32.convertTo(d8, CV_8U, 255.f / range, -vmin * 255.f / range);
    cv::Mat colored;
    cv::applyColorMap(d8, colored, cv::COLORMAP_JET);
    std::string gray = base, color = base;
    auto dot = base.find_last_of('.');
    if (dot != std::string::npos)
    {
        gray = base.substr(0, dot) + "_gray" + base.substr(dot);
        color = base.substr(0, dot) + "_color" + base.substr(dot);
    }
    else
    {
        gray += "_gray.png";
        color += "_color.png";
    }
    bool okG = cv::imwrite(gray, d8);
    bool okC = cv::imwrite(color, colored);
    if (!okG || !okC)
    {
        LOGE("save depth png fail");
        return false;
    }
    LOGD("Saved depth png %s %s", gray.c_str(), color.c_str());
    return true;
}

bool copyAssetToFile(JNIEnv *env, AAssetManager *mgr, const std::string &assetName, const std::string &destPath)
{
    AAsset *asset = AAssetManager_open(mgr, assetName.c_str(), AASSET_MODE_BUFFER);
    if (!asset)
        return false;
    size_t len = AAsset_getLength(asset);
    const void *buf = AAsset_getBuffer(asset);
    if (!buf)
    {
        AAsset_close(asset);
        return false;
    }
    std::ofstream out(destPath, std::ios::binary);
    if (!out)
    {
        AAsset_close(asset);
        return false;
    }
    out.write((const char *)buf, len);
    out.close();
    AAsset_close(asset);
    return true;
}

float estimateDepthFromMat(const cv::Mat &inputMat, const std::string &modelPath, const std::string &cacheDir)
{
    try
    {
        if (inputMat.empty())
        {
            LOGE("empty Mat");
            return -1.f;
        }
        OnnxModelManager &mgr = OnnxModelManager::get();
        if (!mgr.init(modelPath))
        {
            LOGE("model init fail");
            return -1.f;
        }
        int oh = inputMat.rows, ow = inputMat.cols;
        LOGD("Mat %dx%d type=%d", ow, oh, inputMat.type());
        cv::Mat rgba;
        if (inputMat.type() == CV_8UC1)
        {
            cv::cvtColor(inputMat, rgba, cv::COLOR_GRAY2RGBA);
        }
        else if (inputMat.type() == CV_8UC4)
        {
            rgba = inputMat;
        }
        else if (inputMat.type() == CV_8UC3)
        {
            cv::cvtColor(inputMat, rgba, cv::COLOR_BGR2RGBA);
        }
        else
        {
            LOGE("unsupported type");
            return -1.f;
        }
        uint32_t *raw = (uint32_t *)rgba.data;
        std::vector<uint32_t> cropped;
        int dh, dw;
        {
            StepTimer t("CenterCrop");
            CenterCrop(raw, ow, oh, cropped, dw, dh);
        }
        std::vector<float> &tensor = mgr.getInputCache(dh, dw);
        {
            StepTimer t("MatToTensor");
            BitmapToTensor(cropped.data(), dh, dw, tensor);
        }
        Ort::Session *session = mgr.getSession();
        if (!session)
        {
            LOGE("no session");
            return -1.f;
        }
        auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        std::vector<int64_t> shape = {INPUT_BATCH, INPUT_CHANNEL, dh, dw};
        Ort::Value input = Ort::Value::CreateTensor(mem, tensor.data(), tensor.size() * sizeof(float), shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        const char *in_names[] = {"pixel_values"};
        const char *out_names[] = {"predicted_depth", "predicted_normal", "normal_confidence"};
        Ort::RunOptions run_opts;
        run_opts.SetRunLogVerbosityLevel(0);
        double t0 = NowMs();
        auto outputs = session->Run(run_opts, in_names, &input, 1, out_names, 3);
        LOGD("Run ms=%.3f", NowMs() - t0);
        Ort::Value &depth_val = outputs[0];
        auto info = depth_val.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> dshape = info.GetShape();
        size_t dcount = info.GetElementCount();
        if (dcount == 0)
        {
            LOGE("empty depth tensor");
            return -1.f;
        }
        float *depth = depth_val.GetTensorMutableData<float>();
        int64_t hdim = 0, wdim = 0;
        if (dshape.size() >= 4)
        {
            hdim = dshape[dshape.size() - 2];
            wdim = dshape[dshape.size() - 1];
        }
        else if (dshape.size() == 3)
        {
            hdim = dshape[dshape.size() - 2];
            wdim = dshape[dshape.size() - 1];
        }
        else
        {
            hdim = dcount;
            wdim = 1;
        }
        size_t center_idx = 0;
        if (hdim > 0 && wdim > 0)
        {
            size_t ch = (size_t)hdim / 2, cw = (size_t)wdim / 2;
            if (dshape.size() >= 3)
            {
                std::vector<size_t> strides(dshape.size(), 1);
                for (int i = (int)dshape.size() - 2; i >= 0; --i)
                    strides[i] = strides[i + 1] * (size_t)dshape[i + 1];
                if (dshape.size() == 4)
                    center_idx = ch * strides[2] + cw;
                else if (dshape.size() == 3)
                    center_idx = ch * strides[1] + cw;
                else
                    center_idx = ch * wdim + cw;
            }
            else
                center_idx = ch * wdim + cw;
            if (center_idx >= dcount)
                center_idx = 0;
        }
        float center = depth[center_idx];
        LOGD("Center depth=%.4f", center);
#ifdef DEBUG
        std::string dir = cacheDir.empty() ? "/data/data/com.example.onnx_android/cache" : cacheDir;
        static int frame = 0;
        frame++;
        std::string in_npy = dir + "/input_tensor_" + std::to_string(frame) + ".npy";
        SaveDepthAsNpy(in_npy, tensor.data(), tensor.size(), shape);
        std::string d_npy = dir + "/depth_" + std::to_string(frame) + ".npy";
        SaveDepthAsNpy(d_npy, depth, dcount, dshape);
        float mn = *std::min_element(depth, depth + dcount);
        float mx = *std::max_element(depth, depth + dcount);
        std::string d_png = dir + "/depth_" + std::to_string(frame) + ".png";
        SaveDepthWithOpenCV(d_png, depth, dcount, hdim, wdim, dshape, mn, mx); // 保存原始输入图像
        std::string input_png = dir + "/input_" + std::to_string(frame) + ".png";
        cv::Mat inputBgr;
        if (inputMat.type() == CV_8UC4)
            cv::cvtColor(inputMat, inputBgr, cv::COLOR_RGBA2BGR);
        else if (inputMat.type() == CV_8UC1)
            inputBgr = inputMat;
        else if (inputMat.type() == CV_8UC3)
            inputBgr = inputMat;
        else
            inputBgr = inputMat;
        cv::imwrite(input_png, inputBgr);
        cv::Mat cropped_mat(dh, dw, CV_8UC4, cropped.data());
        cv::Mat cropped_bgr;
        cv::cvtColor(cropped_mat, cropped_bgr, cv::COLOR_RGBA2BGR);
        std::string cropped_png = dir + "/input_cropped_" + std::to_string(frame) + ".png";
        cv::imwrite(cropped_png, cropped_bgr);
        LOGD("Debug saved frame %d", frame);
#endif
        return center;
    }
    catch (const Ort::Exception &e)
    {
        LOGE("ORT err %s", e.what());
        return -1.f;
    }
    catch (const std::exception &e)
    {
        LOGE("STD err %s", e.what());
        return -1.f;
    }
    return -1.f;
}

void cleanupDepthModel()
{
    OnnxModelManager::get().freeResources();
}
