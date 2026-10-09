/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/examples/experimental/gemma4/model_builder.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_cpu_options.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/experimental/gemma4/bundle_loader.h"
#include "tensor/examples/experimental/gemma4/kv_bank.h"
#include "tensor/examples/experimental/gemma4/kv_cache.h"
#include "tensor/examples/experimental/gemma4/model_builder_internal.h"
#include "tensor/examples/experimental/gemma4/runner.h"
#include "tensor/examples/gemma4/gemma4_config.h"
#include "tensor/examples/gemma4/gemma4_graph.h"
#include "tensor/examples/gemma4/helpers/quantized_embedding.h"
#include "tensor/runners/litert/litert_dynamic_runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"
#include "tflite/schema/mutable/schema_generated.h"

namespace litert::tensor::examples::experimental::gemma4::cpu {

// Bypasses only checkpoint I/O. Signature discovery and all runtime operations
// are identical to Runner::Create, including input binding and KV transactions.
class RunnerTestPeer {
 public:
  static absl::StatusOr<std::unique_ptr<Runner>> Create(
      Environment& env, LitertDynamicRunner model, LoadedTensors embeddings,
      ActiveKvBank bank, int alignment, bool dynamic_rows, bool strict_shapes,
      const examples::gemma4::Config& config) {
    std::unique_ptr<Runner> runner(new Runner(
        env, std::move(model), std::move(embeddings), std::move(bank),
        alignment, dynamic_rows, strict_shapes, config));
    LRT_TENSOR_RETURN_IF_ERROR(runner->InitializeSignatures());
    return runner;
  }
};

namespace {

using ::absl_testing::StatusIs;
using ::litert::tensor::examples::gemma4::Config;
using ::litert::tensor::examples::gemma4::GemmaEmbeddingTable;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;

struct ShapeMode {
  bool dynamic_prefill_rows;
  bool explicit_dynamic_shapes;
};

Config TinyConfig() {
  Config config = Config::E2B();
  config.vocab_size = 64;
  config.embed_dim = 32;
  config.hidden_dim = 64;
  // Four-token alignment times the 16-byte local head preserves 64-byte
  // host-buffer alignment when the sliding-window view advances.
  config.head_dim = 16;
  config.global_key_size = 32;
  config.num_heads = 2;
  config.num_kv_heads = 1;
  config.num_layers = 6;
  config.per_layer_input_dim = 4;
  config.sliding_window_size = 4;
  config.attention_pattern_size = 2;
  config.frac_shared_layers = 2.0f / 6.0f;
  return config;
}

std::vector<KvOwnerSpec> OwnerSpecs(const Config& config, int count) {
  std::vector<KvOwnerSpec> specs;
  specs.reserve(count);
  for (int owner = 0; owner < count; ++owner) {
    specs.push_back({owner,
                     config.GetLayerType(owner) == Config::LayerType::kGlobal
                         ? config.global_key_size
                         : config.head_dim,
                     0.03125f, 0.03125f, config.num_kv_heads});
  }
  return specs;
}

// Small deterministic, nonuniform weights exercise attention, MLP, PLE, RoPE,
// shared caches and the head. No downloaded checkpoint or tokenizer is needed.
absl::StatusOr<LoadedTensors> TinyWeights(const Config& config) {
  LoadedTensors loaded;
  int seed = 0;
  const auto add = [&](absl::string_view name, Shape shape,
                       std::optional<float> constant = std::nullopt) {
    int count = 1;
    for (int dim : shape) {
      count *= dim;
    }
    std::vector<float> values(count);
    ++seed;
    for (int i = 0; i < count; ++i) {
      values[i] = constant.value_or(0.1f * std::sin(i * 0.73f + seed * 1.31f));
    }
    const std::string key(name);
    loaded.weights_handle.emplace(
        key,
        TensorHandle({.name = key,
                      .type = Type::kFP32,
                      .shape = std::move(shape),
                      .buffer = OwningCpuBuffer::Copy<Type::kFP32>(values)}));
  };
  add("model.embed_tokens.weight", {config.vocab_size, config.embed_dim});
  add("model.embed_tokens_per_layer.weight",
      {config.vocab_size, config.num_layers * config.per_layer_input_dim});
  add("model.norm.weight", {config.embed_dim}, 1.0f);
  add("model.per_layer_projection_norm.weight", {config.per_layer_input_dim},
      1.0f);
  add("lm_head.weight", {config.vocab_size, config.embed_dim});
  add("matched.logits_softcap_reciprocal", {}, 0.03333333507180214f);
  constexpr absl::string_view kProjection = "model.per_layer_model_projection";
  std::vector<int8_t> codes(config.num_layers * config.per_layer_input_dim *
                            config.embed_dim);
  for (int i = 0; i < static_cast<int>(codes.size()); ++i) {
    codes[i] = (i * 7 + i / 11) % 15 - 7;
  }
  const std::string projection_weight_name =
      absl::StrCat(kProjection, ".weight");
  loaded.weights_handle.emplace(
      projection_weight_name,
      TensorHandle(
          {.name = projection_weight_name,
           .type = Type::kI8,
           .shape = {config.num_layers * config.per_layer_input_dim,
                     config.embed_dim},
           .buffer = OwningCpuBuffer::Copy<Type::kI8>(codes),
           .quantization = std::make_shared<PerChannelAffineQuantization>(
               std::vector<float>(
                   config.num_layers * config.per_layer_input_dim, 0.015625f),
               std::vector<int64_t>{0}, 0)}));
  add(absl::StrCat(kProjection, ".input_scale"), {}, 0.03125f);
  add(absl::StrCat(kProjection, ".output_scale"), {}, 0.015625f);
  for (int layer = 0; layer < config.num_layers; ++layer) {
    const std::string prefix = absl::StrCat("model.layers.", layer);
    const int dim = config.GetLayerType(layer) == Config::LayerType::kGlobal
                        ? config.global_key_size
                        : config.head_dim;
    for (absl::string_view norm :
         {"input_layernorm", "post_attention_layernorm",
          "pre_feedforward_layernorm", "post_feedforward_layernorm",
          "post_per_layer_input_norm"}) {
      add(absl::StrCat(prefix, ".", norm, ".weight"), {config.embed_dim}, 1.0f);
    }
    for (absl::string_view norm : {"q_norm", "k_norm"}) {
      add(absl::StrCat(prefix, ".self_attn.", norm, ".weight"), {dim}, 1.0f);
    }
    add(absl::StrCat(prefix, ".self_attn.q_proj.weight"),
        {config.num_heads * dim, config.embed_dim});
    add(absl::StrCat(prefix, ".self_attn.k_proj.weight"),
        {config.num_kv_heads * dim, config.embed_dim});
    add(absl::StrCat(prefix, ".self_attn.v_proj.weight"),
        {config.num_kv_heads * dim, config.embed_dim});
    add(absl::StrCat(prefix, ".self_attn.o_proj.weight"),
        {config.embed_dim, config.num_heads * dim});
    add(absl::StrCat(prefix, ".mlp.gate_proj.weight"),
        {config.hidden_dim, config.embed_dim});
    add(absl::StrCat(prefix, ".mlp.up_proj.weight"),
        {config.hidden_dim, config.embed_dim});
    add(absl::StrCat(prefix, ".mlp.down_proj.weight"),
        {config.embed_dim, config.hidden_dim});
    add(absl::StrCat(prefix, ".per_layer_input_gate.weight"),
        {config.per_layer_input_dim, config.embed_dim});
    add(absl::StrCat(prefix, ".per_layer_projection.weight"),
        {config.embed_dim, config.per_layer_input_dim});
    add(absl::StrCat(prefix, ".layer_scalar"), {1}, 0.8f + layer * 0.02f);
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      loaded.token_embedding,
      GemmaEmbeddingTable::Create(
          loaded.weights_handle.at("model.embed_tokens.weight")));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      loaded.emb_per_layer_table,
      GemmaEmbeddingTable::Create(
          loaded.weights_handle.at("model.embed_tokens_per_layer.weight")));
  return loaded;
}

absl::Status CompareBanks(const ActiveKvBank& actual,
                          const ActiveKvBank& expected, int num_owners) {
  if (actual.length() != expected.length()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Bank length mismatch: ", actual.length(), " vs ", expected.length()));
  }
  for (int owner = 0; owner < num_owners; ++owner) {
    LRT_TENSOR_ASSIGN_OR_RETURN(absl::Span<const int8_t> actual_keys,
                                actual.Keys(owner, 0, actual.length()));
    LRT_TENSOR_ASSIGN_OR_RETURN(absl::Span<const int8_t> expected_keys,
                                expected.Keys(owner, 0, expected.length()));
    if (actual_keys != expected_keys) {
      return absl::FailedPreconditionError(
          absl::StrCat("Key cache mismatch for owner ", owner));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(absl::Span<const int8_t> actual_values,
                                actual.Values(owner, 0, actual.length()));
    LRT_TENSOR_ASSIGN_OR_RETURN(absl::Span<const int8_t> expected_values,
                                expected.Values(owner, 0, expected.length()));
    if (actual_values != expected_values) {
      return absl::FailedPreconditionError(
          absl::StrCat("Value cache mismatch for owner ", owner));
    }
  }
  return absl::OkStatus();
}

TEST(ModelBuilderValidationTest, RejectsInvalidPrefillRows) {
  for (int rows : {0, 1, 31, 33, 1025, 2048}) {
    SCOPED_TRACE(rows);
    ModelFactory factory;
    EXPECT_THAT(AddGemma4Signatures(factory, {}, {}, {.prefill_rows = rows}),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("power-of-two")));
  }
}

TEST(ModelBuilderValidationTest, RejectsMissingOrInvalidOwners) {
  ModelFactory factory;
  EXPECT_THAT(
      AddGemma4Signatures(factory, {}, {}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("15 E2B")));

  std::vector<KvOwnerSpec> specs = OwnerSpecs(Config::E2B(), 15);
  specs[2].owner = 1;
  EXPECT_THAT(
      AddGemma4Signatures(factory, {}, specs),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("metadata")));

  specs = OwnerSpecs(Config::E2B(), 15);
  specs[0].num_heads = 2;
  EXPECT_THAT(
      AddGemma4Signatures(factory, {}, specs),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("metadata")));

  specs = OwnerSpecs(Config::E2B(), 15);
  specs[0].head_dim = 512;
  EXPECT_THAT(
      AddGemma4Signatures(factory, {}, specs),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("metadata")));

  for (float bad_scale : {0.0f, -0.5f, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(bad_scale);
    specs = OwnerSpecs(Config::E2B(), 15);
    specs[0].key_scale = bad_scale;
    EXPECT_THAT(
        AddGemma4Signatures(factory, {}, specs),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("metadata")));
  }
}

TEST(ModelBuilderValidationTest, RejectsMissingWeightsBeforeAuthoring) {
  ModelFactory factory;
  EXPECT_THAT(
      AddGemma4Signatures(factory, {}, OwnerSpecs(Config::E2B(), 15)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Missing model weight")));
}

TEST(ModelBuilderTest, CacheSharingUsesLastLocalAndGlobalOwners) {
  EXPECT_THAT(examples::gemma4::GetKvCacheSharingPatterns(TinyConfig()),
              ElementsAre(0, 1, 2, 3, 2, 3));
  for (const Config& config : {Config::E2B(), Config::E4B()}) {
    const std::vector<int> owners =
        examples::gemma4::GetKvCacheSharingPatterns(config);
    const int count = config.num_layers == 35 ? 15 : 24;
    for (int i = 0; i < config.num_layers; ++i) {
      EXPECT_EQ(owners[i],
                i < count ? i
                : config.GetLayerType(i) == Config::LayerType::kGlobal
                    ? count - 1
                    : count - 2);
    }
  }
}

class ModelBuilderExecutionTest : public testing::TestWithParam<ShapeMode> {
 protected:
  void SetUp() override {
    Expected<Environment> env = Environment::Create({});
    ABSL_CHECK(env.HasValue()) << env.Error().Message();
    env_.emplace(std::move(*env));
    Expected<Options> options = Options::Create();
    ABSL_CHECK(options.HasValue()) << options.Error().Message();
    options_.emplace(std::move(*options));
    ABSL_CHECK(options_->SetHardwareAccelerators(HwAccelerators::kCpu));
    Expected<CpuOptions&> cpu = options_->GetCpuOptions();
    ABSL_CHECK(cpu.HasValue()) << cpu.Error().Message();
    ABSL_CHECK(cpu->SetNumThreads(1));
    ABSL_CHECK(cpu->SetXNNPackFlags(
        TFLITE_XNNPACK_DELEGATE_FLAG_QS8 |
        TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS));
    ABSL_CHECK(cpu->SetHintFullyDelegatedToSingleDelegate(true));
  }

  absl::StatusOr<Runner*> NewRunner(int capacity = 32) {
    LRT_TENSOR_ASSIGN_OR_RETURN(LoadedTensors weights, TinyWeights(config_));
    const std::vector<KvOwnerSpec> specs = OwnerSpecs(config_, 4);
    ModelFactory factory;
    const ShapeMode mode = GetParam();
    const ModelAuthoringOptions authoring{
        .prefill_rows = 4,
        .dynamic_prefill_rows = mode.dynamic_prefill_rows,
        .explicit_dynamic_shapes = mode.explicit_dynamic_shapes};
    LRT_TENSOR_RETURN_IF_ERROR(model_builder_internal::AddSignatures(
        factory, config_, weights, specs, authoring));
    LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<char> bytes,
                                factory.CreateFlatbuffer());
    models_.push_back(std::make_unique<std::vector<char>>(std::move(bytes)));
    const std::vector<char>& model = *models_.back();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        LitertDynamicRunner compiled,
        LitertDynamicRunner::Create(
            *env_,
            absl::Span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(model.data()), model.size()),
            *options_));
    LRT_TENSOR_ASSIGN_OR_RETURN(ActiveKvBank bank,
                                ActiveKvBank::Create(specs, capacity));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::unique_ptr<Runner> runner,
        RunnerTestPeer::Create(*env_, std::move(compiled), std::move(weights),
                               std::move(bank), 4,
                               authoring.dynamic_prefill_rows,
                               authoring.explicit_dynamic_shapes, config_));
    runners_.push_back(std::move(runner));
    return runners_.back().get();
  }

  const Config config_ = TinyConfig();
  std::optional<Environment> env_;
  std::optional<Options> options_;
  // Model bytes and environment must outlive all compiled runners.
  std::vector<std::unique_ptr<std::vector<char>>> models_;
  std::vector<std::unique_ptr<Runner>> runners_;
};

TEST_P(ModelBuilderExecutionTest, ChunkedPrefillMatchesTokenByTokenDecode) {
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Runner * chunked, NewRunner());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Runner * reference, NewRunner());
  const std::vector<int32_t> tokens{2, 5, 11, 17, 23, 7, 9, 3, 31, 4, 29, 13};
  // Reuse the same compiled models through shorter/longer prompts, empty
  // history, partial chunks and both sides of the sliding-window boundary.
  for (int prefix : {0, 1, 3, 4, 5, 11, 2}) {
    SCOPED_TRACE(prefix);
    chunked->Reset();
    reference->Reset();
    ASSERT_THAT(
        chunked->Prefill(absl::MakeConstSpan(tokens).subspan(0, prefix)),
        IsOk());
    for (int i = 0; i < prefix; ++i) {
      ASSERT_THAT(reference->Decode(tokens[i]), IsOk());
    }
    EXPECT_EQ(chunked->bank().length(), prefix);
    EXPECT_THAT(CompareBanks(chunked->bank(), reference->bank(), 4), IsOk());
    for (int token : {tokens[prefix], 19}) {
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> actual,
                                      chunked->Decode(token));
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> expected,
                                      reference->Decode(token));
      ASSERT_EQ(actual.size(), config_.vocab_size);
      ASSERT_EQ(expected.size(), actual.size());
      for (int i = 0; i < static_cast<int>(actual.size()); ++i) {
        EXPECT_TRUE(std::isfinite(actual.data()[i]));
        EXPECT_NEAR(actual.data()[i], expected.data()[i], 1e-4f)
            << "logit=" << i;
      }
      EXPECT_GT(std::abs(actual.data()[0] - actual.data()[1]), 1e-4f);
    }
    EXPECT_THAT(CompareBanks(chunked->bank(), reference->bank(), 4), IsOk());
  }
}

TEST_P(ModelBuilderExecutionTest,
       InvalidTokenAndCapacityFailurePreserveCommittedCache) {
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Runner * runner, NewRunner(4));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Runner * reference, NewRunner(4));
  const std::vector<int32_t> prefix{2, 5, 11};
  ASSERT_THAT(runner->Prefill(prefix), IsOk());
  ASSERT_THAT(reference->Prefill(prefix), IsOk());
  EXPECT_THAT(runner->Decode(-1), Not(IsOk()));
  EXPECT_THAT(runner->Decode(config_.vocab_size), Not(IsOk()));
  const std::vector<int32_t> bad_chunk{7, -1};
  EXPECT_THAT(runner->Prefill(bad_chunk), Not(IsOk()));
  EXPECT_THAT(CompareBanks(runner->bank(), reference->bank(), 4), IsOk());
  ASSERT_THAT(runner->Decode(17), IsOk());
  ASSERT_THAT(reference->Decode(17), IsOk());
  EXPECT_THAT(runner->Decode(23), Not(IsOk()));
  EXPECT_THAT(CompareBanks(runner->bank(), reference->bank(), 4), IsOk());
  runner->Reset();
  EXPECT_EQ(runner->bank().length(), 0);
  EXPECT_THAT(runner->Decode(23), IsOk());
  EXPECT_EQ(runner->bank().length(), 1);
}

TEST_P(ModelBuilderExecutionTest,
       SignaturesExposeOnlyNeededCachesAndDynamicDimensions) {
  const ShapeMode mode = GetParam();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Runner * runner, NewRunner());
  EXPECT_EQ(runner->prefill_rows(), 4);
  const tflite::Model* model = tflite::GetModel(models_.back()->data());
  ASSERT_EQ(model->signature_defs()->size(), 2);
  for (const tflite::SignatureDef* sig : *model->signature_defs()) {
    const bool decode = sig->signature_key()->str() == "decode";
    const tflite::SubGraph* graph =
        model->subgraphs()->Get(sig->subgraph_index());
    EXPECT_EQ(sig->outputs()->size(), decode ? 9 : 8);
    bool saw_last_cache = false;
    bool saw_embedding = false;
    for (const tflite::TensorMap* entry : *sig->inputs()) {
      const std::string name = entry->name()->str();
      const tflite::Tensor* tensor =
          graph->tensors()->Get(entry->tensor_index());
      EXPECT_THAT(name, Not(HasSubstr(".weight")));
      if (name == "model.layers.3.self_attn.past_k") {
        saw_last_cache = true;
      }
      EXPECT_THAT(name, Not(HasSubstr("model.layers.4.self_attn.past_")));
      EXPECT_THAT(name, Not(HasSubstr("model.layers.5.self_attn.past_")));
      if (name == "embedded_input") {
        saw_embedding = true;
        if (mode.explicit_dynamic_shapes) {
          const flatbuffers::Vector<int32_t>* shape = tensor->shape_signature();
          if (shape == nullptr || shape->empty()) {
            shape = tensor->shape();
          }
          EXPECT_EQ(shape->Get(1), !decode && mode.dynamic_prefill_rows ? -1
                                   : decode                             ? 1
                                                                        : 4);
        }
      }
      if (mode.explicit_dynamic_shapes && absl::StrContains(name, ".past_k")) {
        ASSERT_NE(tensor->shape_signature(), nullptr);
        EXPECT_EQ(tensor->shape_signature()->Get(2), -1);
      }
    }
    EXPECT_TRUE(saw_embedding);
    EXPECT_EQ(saw_last_cache, decode);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ShapeModes, ModelBuilderExecutionTest,
    testing::Values(
        ShapeMode{.dynamic_prefill_rows = false,
                  .explicit_dynamic_shapes = false},
        ShapeMode{.dynamic_prefill_rows = false,
                  .explicit_dynamic_shapes = true},
        ShapeMode{.dynamic_prefill_rows = true,
                  .explicit_dynamic_shapes = false},
        ShapeMode{.dynamic_prefill_rows = true,
                  .explicit_dynamic_shapes = true}));

}  // namespace
}  // namespace litert::tensor::examples::experimental::gemma4::cpu
