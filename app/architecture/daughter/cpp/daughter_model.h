// SPDX-FileCopyrightText: 2026 AurielSolaris
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>

#include "model.h"

namespace neko {

class Json;

// The EIM1 poetry checkpoint predates the usual Hugging Face model_type field.
bool isDaughterConfig(const Json& config);

class DaughterModel final : public Model {
public:
    DaughterModel(const std::string& dir, const LoadOptions& opt, const ProgressFn& progress);

    const char* architecture() const override { return "daughter"; }
    std::string weightsLabel() const override { return "FP32"; }
    int retainedContextOnFull() const override { return kContext / 2; }
    std::vector<DebugStage> debugStages() const override { return {}; }
    void forward(const int* tokens, int T, int pos0, float* logits) override;

private:
    static constexpr int kWidth = 128;
    static constexpr int kContext = 128;
    static constexpr int kVocab = 384;
    static constexpr int kHeads = 2;
    static constexpr int kLayers = 2;

    using Hidden = std::array<float, kWidth>;
    using Scores = std::array<float, kContext>;

    struct Attention {
        std::vector<float> query, key;
        std::array<Hidden, kContext> keys{};
        void score(const Hidden& input, const float* positionBias, int pos, Scores& scores);
    };

    struct Head {
        Attention attention;
        std::vector<float> value, output;
        std::array<Hidden, kContext> values{};
    };

    struct Layer {
        std::array<Head, kHeads> heads;
        std::vector<float> first, second;
    };

    void step(int token, int pos, float* logits);

    std::array<Layer, kLayers> layers_;
    Attention pointer_;
    std::array<int, kContext> tokens_{};
    std::array<std::vector<float>, kHeads + 1> positionBias_;
    std::vector<float> embedding_, output_, bias_;
};

}  // namespace neko
