// SPDX-FileCopyrightText: 2026 AurielSolaris
// SPDX-License-Identifier: GPL-3.0-or-later

#include "model.h"

#include <dirent.h>

#include <algorithm>

#include "common.h"
#include "daughter_model.h"
#include "gpt2_model.h"
#include "granite_model.h"
#include "json.h"
#include "qwen3_model.h"
#include "tensor_store.h"

namespace neko {

std::string Model::deviceName() const {
    if (gpu_) return gpu_->deviceName();
    return pool_ ? "NEON x" + std::to_string(pool_->size()) : "CPU";
}

std::string Model::weightsLabel() const {
    std::string s = weightFormatName(weights_);
    if (weights_ != WeightFormat::F16 && (used_ & (1u << int(WeightFormat::F16)))) s += " + FP16";
    return s;
}

MemoryStats Model::memory(int cachedTokens) const {
    MemoryStats m;
    m.weights = weightBytes_;
    m.workspace = workBytes_;
    m.kvUsed = size_t(cachedTokens) * kvBytesPerToken_;
    m.kvCapacity = size_t(shape_.context) * kvBytesPerToken_;
    m.kvResident = kvPreallocated_ ? m.kvCapacity : m.kvUsed;
    const size_t state = stateBytes_.load(std::memory_order_relaxed);
    m.kvUsed += state;
    m.kvCapacity += state;
    m.kvResident += state;
    return m;
}

QMatrix Model::matrix(TensorStore& ts, std::initializer_list<std::string> names) {
    QMatrix out;
    for (auto& n : names) {
        RowSource src = ts.rows(n);
        WeightFormat f = formatFor(src.cols, weights_);
        noteFormat(f);
        QMatrix m = quantizeMatrix(f, src.rows, src.cols, src.read, pool_.get());
        if (out.empty()) out = std::move(m);
        else out.appendRows(m);
    }
    return out;
}

QMatrix Model::scaledMatrix(TensorStore& ts, const std::string& name, float scale) {
    RowSource src = ts.rows(name);
    WeightFormat f = formatFor(src.cols, weights_);
    noteFormat(f);
    auto read = src.read;
    const int cols = src.cols;
    return quantizeMatrix(f, src.rows, cols, [read, cols, scale](int r, float* out) {
        read(r, out);
        for (int c = 0; c < cols; c++) out[c] *= scale;
    }, pool_.get());
}

QMatrix Model::matrix(const std::vector<uint16_t>& f16, int rows, int cols) {
    WeightFormat f = formatFor(cols, weights_);
    noteFormat(f);
    const uint16_t* p = f16.data();
    return quantizeMatrix(f, rows, cols, [p, cols](int r, float* out) {
        const uint16_t* src = p + size_t(r) * size_t(cols);
        for (int c = 0; c < cols; c++) out[c] = f16_to_f32(src[c]);
    }, pool_.get());
}

gpu::Buffer* Model::weightBuffer(size_t bytes, const void* data) {
    weightBytes_ += bytes;
    return gpu_->create(bytes, data);
}

GpuMatrix Model::weightBuffer(const QMatrix& m) {
    return {weightBuffer(m.bytes(), m.data.data()), m.format, m.rowBytes};
}

gpu::Buffer* Model::kvBuffer(size_t bytes) {
    kvPreallocated_ = true;
    return gpu_->create(bytes);
}

gpu::Buffer* Model::workBuffer(size_t bytes, bool readback) {
    workBytes_ += bytes;
    return gpu_->create(bytes, nullptr, readback);
}

void Model::gpuMatmul(const GpuMatrix& w, int rows, gpu::Buffer* x, gpu::Buffer* bias, gpu::Buffer* y, int K,
                      int yStride, int T, int flags, int xRow0, int nOffset) {
    const gpu::Kernel k = w.format == WeightFormat::FP8   ? gpu::Kernel::MatmulQ8
                          : w.format == WeightFormat::FP4 ? gpu::Kernel::MatmulQ4
                                                          : gpu::Kernel::Matmul;
    gpu::Buffer* binds[4] = {x, w.buf, bias, y};
    const int32_t params[8] = {K, yStride, T, flags, xRow0, nOffset, 0, 0};
    gpu_->dispatch(k, binds, params, uint32_t(rows), uint32_t((T + 3) / 4));
}

void Model::openCheckpoint(const std::string& dir, TensorStore& ts) {
    std::vector<std::string> st, pt;
    DIR* d = opendir(dir.c_str());
    if (!d) fail("cannot open model folder " + dir);
    while (dirent* e = readdir(d)) {
        std::string n = e->d_name;
        if (ends_with(n, ".safetensors")) st.push_back(dir + "/" + n);
        else if (ends_with(n, ".pt") || ends_with(n, ".pth") || ends_with(n, ".bin")) pt.push_back(dir + "/" + n);
    }
    closedir(d);
    std::sort(st.begin(), st.end());
    std::sort(pt.begin(), pt.end());
    if (st.empty() && pt.empty()) fail("no .safetensors or .pt checkpoint in " + dir);
    // Prefer safetensors (zero-copy, no pickle); PyTorch checkpoints are single files.
    std::vector<std::string> files = st.empty() ? std::vector<std::string>{pt.front()} : st;
    format_ = st.empty() ? "pytorch" : "safetensors";
    for (auto& f : files) ts.addFile(f);
}

void Model::checkBatch(const int* tokens, int T, int pos0) const {
    if (T <= 0 || T > kMaxBatch) fail("forward: bad batch size");
    if (pos0 + T > shape_.context) fail("forward: context overflow");
    for (int t = 0; t < T; t++)
        if (tokens[t] < 0 || tokens[t] >= shape_.vocab) fail("forward: token id out of range");
}

void Model::startGpu(BackendPref pref, const ProgressFn& progress,
                     const std::function<bool(gpu::ComputeBackend&, std::string&)>& compatible,
                     const std::function<void()>& load, const std::function<void()>& unload) {
    std::vector<BackendPref> order;
    switch (pref) {
        case BackendPref::Vulkan: case BackendPref::Auto: order = {BackendPref::Vulkan, BackendPref::OpenGL}; break;
        case BackendPref::OpenGL: order = {BackendPref::OpenGL, BackendPref::Vulkan}; break;
        case BackendPref::CPU: break;
    }
    for (BackendPref b : order) {
        const bool vk = b == BackendPref::Vulkan;
        const char* label = vk ? "Vulkan" : "OpenGL ES";
        std::string err;
        progress(0.04f, std::string("Starting ") + label);
        std::unique_ptr<gpu::ComputeBackend> be = vk ? gpu::createVulkan(err) : gpu::createGles(err);
        if (be && !compatible(*be, err)) be.reset();
        if (be && !gpu::selfTest(*be, err)) be.reset();
        if (!be) {
            note_ += std::string(label) + ": " + err + "\n";
            NEKO_LOGW("%s unavailable: %s", label, err.c_str());
            continue;
        }
        // Self-test buffers are tiny; recreate the backend so the model starts from a clean allocation state.
        be.reset();
        be = vk ? gpu::createVulkan(err) : gpu::createGles(err);
        if (!be) continue;
        gpu_ = std::move(be);
        try {
            load();
            return;
        } catch (const std::exception& e) {
            note_ += std::string(label) + ": " + e.what() + "\n";
            NEKO_LOGW("%s load failed: %s", label, e.what());
            unload();
            gpu_.reset();
            weightBytes_ = workBytes_ = 0;
            kvPreallocated_ = false;
        }
    }
}

std::string readModelType(const std::string& dir) {
    Json c = Json::parseFile(dir + "/config.json");
    std::string type = c.getStr("model_type", "");
    if (!type.empty()) return type;
    for (auto& a : c["architectures"].items()) {
        if (starts_with(a.str(), "GPT2")) return "gpt2";
        if (starts_with(a.str(), "Qwen3")) return "qwen3";
        if (starts_with(a.str(), "GraniteMoeHybrid")) return "granitemoehybrid";
    }
    return isDaughterConfig(c) ? "daughter" : "unknown";
}

std::unique_ptr<Model> loadModel(const std::string& type, const std::string& dir, const LoadOptions& opt,
                                 const ProgressFn& progress) {
    if (type == "gpt2") return std::make_unique<Gpt2Model>(dir, opt, progress);
    if (type == "qwen3") return std::make_unique<Qwen3Model>(dir, opt, progress);
    if (type == "granitemoehybrid") return std::make_unique<GraniteModel>(dir, opt, progress);
    if (type == "daughter") return std::make_unique<DaughterModel>(dir, opt, progress);
    fail("unsupported architecture '" + type + "' (NekoChat runs GPT-2, Qwen3, Granite 4.0-H and Daughter models)");
}

}  // namespace neko
