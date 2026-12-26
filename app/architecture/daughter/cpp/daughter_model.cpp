// SPDX-FileCopyrightText: 2026 AurielSolaris
// SPDX-License-Identifier: GPL-3.0-or-later

#include "daughter_model.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "common.h"
#include "json.h"
#include "tensor_store.h"

namespace neko {
namespace {

float dot(const float* a, const float* b, int width) {
    // Independent accumulators let this vectorize on both ARM and host builds.
    float sums[4]{};
    for (int i = 0; i < width; i += 4)
        for (int j = 0; j < 4; ++j) sums[j] += a[i + j] * b[i + j];
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

template <size_t Width>
void project(const std::vector<float>& matrix, const std::array<float, Width>& x, float* out, int rows) {
    for (int i = 0; i < rows; ++i)
        out[i] = dot(matrix.data() + size_t(i) * Width, x.data(), Width);
}

template <size_t Width>
std::array<float, Width> normalized(const std::array<float, Width>& x) {
    float scale = 1.0f / std::sqrt(dot(x.data(), x.data(), Width) / Width + 1e-6f);
    std::array<float, Width> out;
    for (size_t i = 0; i < Width; ++i) out[i] = scale * x[i];
    return out;
}

}  // namespace

bool isDaughterConfig(const Json& config) {
    const auto& shape = config["config"];
    return config.getStr("model_type", "").empty() &&
           shape.getNum("vocab", 0) == 384 && shape.getNum("width", 0) == 128 &&
           shape.getNum("period", 0) == 128 && shape.getNum("heads", 0) == 2 &&
           shape.getNum("layers", 0) == 2 &&
           config["vocab"].isArray() && config["vocab"].size() == 384 &&
           config["vocab"][size_t(0)].str() == "~" &&
           config["vocab"][size_t(1)].str() == "＊";
}

DaughterModel::DaughterModel(const std::string& dir, const LoadOptions& opt, const ProgressFn& progress)
    : Model(opt) {
    if (!isDaughterConfig(Json::parseFile(dir + "/config.json"))) fail("Invalid Daughter model config");
    shape_ = {kVocab, kContext, kLayers, kWidth, kHeads, kHeads, kWidth};
    note_ = "Daughter runs on the CPU with FP32 weights.";
    if (progress) progress(0.1f, "Loading Daughter weights");

    TensorStore tensors;
    openCheckpoint(dir, tensors);
    for (const auto& entry : tensors.all()) params_ += entry.second.numel();
    auto load = [&](const std::string& name, int rows, int cols) {
        const auto& tensor = tensors.get(name);
        if (tensor.shape != std::vector<int64_t>{rows, cols}) fail("Wrong tensor shape: " + name);
        return tensors.toF32(name);
    };
    auto loadMatrix = [&](const std::string& name, int rows, int cols) {
        auto data = load(name, rows, cols);
        weightBytes_ += data.size() * sizeof(float);
        return data;
    };

    // Fold the learned projection of each character descriptor into the embeddings.
    auto descriptors = load("descriptors", kWidth, kVocab);
    auto embedding = [&](const std::string& prefix) {
        auto word = load(prefix + ".word", kWidth, kVocab);
        auto meaning = load(prefix + ".meaning", kWidth, kWidth);
        std::vector<float> result(kVocab * kWidth);
        for (int id = 0; id < kVocab; ++id) {
            Hidden descriptor;
            for (int i = 0; i < kWidth; ++i) descriptor[i] = descriptors[i * kVocab + id];
            float* row = result.data() + id * kWidth;
            project(meaning, descriptor, row, kWidth);
            for (int i = 0; i < kWidth; ++i) row[i] += word[i * kVocab + id];
        }
        weightBytes_ += result.size() * sizeof(float);
        return result;
    };
    embedding_ = embedding("input");
    output_ = embedding("output");
    bias_ = loadMatrix("bias", kContext, kVocab);
    for (int i = 0; i <= kHeads; ++i)
        positionBias_[i] = loadMatrix("position." + std::to_string(i), kContext, kContext);

    auto loadAttention = [&](Attention& attention, const std::string& name) {
        attention.query = loadMatrix(name + ".q", kWidth, kWidth);
        attention.key = loadMatrix(name + ".k", kWidth, kWidth);
    };
    for (int l = 0; l < kLayers; ++l) {
        auto& layer = layers_[l];
        auto name = "layers." + std::to_string(l);
        layer.first = loadMatrix(name + ".first", kWidth, kWidth);
        layer.second = loadMatrix(name + ".second", kWidth, kWidth);
        for (int i = 0; i < kHeads; ++i) {
            auto& head = layer.heads[i];
            auto prefix = name + ".heads." + std::to_string(i);
            loadAttention(head.attention, prefix);
            head.value = loadMatrix(prefix + ".v", kWidth, kWidth);
            head.output = loadMatrix(prefix + ".o", kWidth, kWidth);
        }
    }
    loadAttention(pointer_, "pointer");
    kvBytesPerToken_ = sizeof(int) + (2 * kLayers * kHeads + 1) * sizeof(Hidden);
    kvPreallocated_ = true;
    if (progress) progress(1.0f, "Daughter ready");
}

void DaughterModel::Attention::score(const Hidden& input, const float* positionBias, int pos, Scores& scores) {
    Hidden q;
    project(query, input, q.data(), kWidth);
    project(key, input, keys[pos].data(), kWidth);
    constexpr int half = kWidth / 2;
    float scale = 1.0f / std::sqrt(float(kWidth));
    for (int i = 0; i <= pos; ++i) {
        // The first half of the key comes from the preceding character (zeros at position 0).
        float previous = i == 0 ? 0.0f : dot(q.data(), keys[i - 1].data(), half);
        float current = dot(q.data() + half, keys[i].data() + half, half);
        scores[i] = (previous + current) * scale + positionBias[i];
    }
}

void DaughterModel::step(int token, int pos, float* logits) {
    tokens_[pos] = token;
    Hidden x;
    std::copy_n(embedding_.data() + token * kWidth, kWidth, x.data());
    Scores scores;
    for (auto& layer : layers_) {
        const auto h = normalized(x);
        for (int i = 0; i < kHeads; ++i) {
            auto& head = layer.heads[i];
            head.attention.score(h, positionBias_[i].data() + pos * kContext, pos, scores);
            project(head.value, h, head.values[pos].data(), kWidth);

            float maximum = *std::max_element(scores.begin(), scores.begin() + pos + 1);
            float total = 0;
            Hidden weighted{};
            for (int j = 0; j <= pos; ++j) {
                float probability = std::exp(scores[j] - maximum);
                total += probability;
                for (int k = 0; k < kWidth; ++k) weighted[k] += probability * head.values[j][k];
            }
            for (float& value : weighted) value /= total;
            Hidden out;
            project(head.output, weighted, out.data(), kWidth);
            for (int k = 0; k < kWidth; ++k) x[k] += out[k];
        }
        Hidden act, out;
        project(layer.first, normalized(x), act.data(), kWidth);
        for (float& value : act) value = std::max(0.0f, value);
        project(layer.second, act, out.data(), kWidth);
        for (int i = 0; i < kWidth; ++i) x[i] += out[i];
    }

    auto h = normalized(x);
    pointer_.score(h, positionBias_[kHeads].data() + pos * kContext, pos, scores);
    if (!logits) return;

    project(output_, h, logits, kVocab);
    const float* bias = bias_.data() + pos * kVocab;
    for (int i = 0; i < kVocab; ++i) logits[i] += bias[i];

    // A character can be emitted directly or copied from any position in the window.
    // Both choices share one softmax. Use log-sum-exp to merge duplicate character scores.
    for (int i = 0; i <= pos; ++i) {
        float& score = logits[tokens_[i]];
        float high = std::max(score, scores[i]);
        score = high + std::log1p(std::exp(std::min(score, scores[i]) - high));
    }
    float maximum = *std::max_element(logits, logits + kVocab);
    float sum = 0;
    for (int i = 0; i < kVocab; ++i) sum += std::exp(logits[i] - maximum);
    float normalizer = maximum + std::log(sum);
    for (int i = 0; i < kVocab; ++i) logits[i] -= normalizer;
    logits[1] = -std::numeric_limits<float>::infinity();  // The sampler never emits the unknown character.
}

void DaughterModel::forward(const int* tokens, int T, int pos0, float* logits) {
    checkBatch(tokens, T, pos0);
    for (int i = 0; i < T; ++i) step(tokens[i], pos0 + i, i + 1 == T ? logits : nullptr);
}

}  // namespace neko
