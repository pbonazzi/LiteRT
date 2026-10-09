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

#include "tensor/examples/experimental/gemma4/bundle_loader.h"

#include <sys/stat.h>

#include <cerrno>
#include <cstdio>
#include <fstream>
#include <ios>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/experimental/gemma4/kv_cache.h"
#include "tensor/examples/gemma4/gemma4_config.h"
#include "tensor/utils/matchers.h"

namespace litert::tensor::examples::experimental::gemma4::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::litert::tensor::examples::gemma4::Config;
using ::testing::HasSubstr;

std::string BuildManifest(const Config& config) {
  const int owners = config.num_kv_heads == 2 ? 24 : 15;
  std::string text = absl::StrCat(
      R"({"schema_version":2,"status":"complete","unmapped_float_coefficients":[],)",
      R"("experimental_storage":"compact_int2_v1","model_config":{"variant":")",
      config.num_kv_heads == 2 ? "e4b" : "e2b", R"(","embed_dim":)",
      config.embed_dim, R"(,"hidden_dim":)", config.hidden_dim,
      R"(,"num_layers":)", config.num_layers, R"(,"num_heads":)",
      config.num_heads, R"(,"num_kv_heads":)", config.num_kv_heads,
      R"(,"vocab_size":)", config.vocab_size, R"(,"num_kv_owners":)", owners,
      R"(,"attention_pattern_size":)", config.attention_pattern_size,
      R"(,"head_dim":)", config.head_dim, R"(,"global_key_size":)",
      config.global_key_size, R"(,"per_layer_input_dim":)",
      config.per_layer_input_dim, R"(,"sliding_window_size":)",
      config.sliding_window_size, R"(},"kv_cache_specs":[)");
  // Deliberately reversed: the public result must be indexed by owner ID.
  for (int owner = owners - 1; owner >= 0; --owner) {
    if (owner != owners - 1) {
      text += ',';
    }
    const int dim =
        config.GetLayerType(owner) == Config::LayerType::kGlobal ? 512 : 256;
    absl::StrAppend(
        &text, R"({"owner":)", owner, R"(,"head_dim":)", dim,
        R"(,"zero_point":0,"key_scale":0.03125,"value_scale":0.0625,)",
        R"("key_shape_template":[1,)", config.num_kv_heads,
        R"(,"capacity",)", dim, R"(],"value_shape_template":[1,)",
        config.num_kv_heads, ",", dim, R"(,"capacity"]})");
  }
  return absl::StrCat(text, R"(],"tensors":[]})");
}

std::string ReplaceInManifest(absl::string_view before,
                              absl::string_view after) {
  std::string text = BuildManifest(Config::E2B());
  const std::string::size_type pos = text.find(before);
  ABSL_CHECK_NE(pos, std::string::npos) << "Missing substring: " << before;
  text.replace(pos, before.size(), after);
  return text;
}

class BundleLoaderTest : public testing::Test {
 protected:
  void SetUp() override {
    const testing::TestInfo* test_info =
        testing::UnitTest::GetInstance()->current_test_info();
    ABSL_CHECK_NE(test_info, nullptr);
    directory_ = absl::StrCat(testing::TempDir(), "/gemma4_bundle_",
                              test_info->test_suite_name(), "_",
                              test_info->name());
    if (mkdir(directory_.c_str(), 0755) != 0) {
      ABSL_CHECK_EQ(errno, EEXIST) << "Failed to create " << directory_;
    }
    manifest_path_ = absl::StrCat(directory_, "/manifest.json");
    std::remove(manifest_path_.c_str());
  }

  void TearDown() override { std::remove(manifest_path_.c_str()); }

  absl::Status WriteManifest(absl::string_view text) const {
    std::ofstream file(manifest_path_, std::ios::binary);
    if (!file) {
      return absl::InternalError(
          absl::StrCat("Failed to open ", manifest_path_));
    }
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!file) {
      return absl::InternalError(
          absl::StrCat("Failed to write ", manifest_path_));
    }
    return absl::OkStatus();
  }

  std::string directory_;
  std::string manifest_path_;
};

TEST_F(BundleLoaderTest, LoadsAndSortsE2BOwnersWithoutTensorFiles) {
  ASSERT_THAT(WriteManifest(BuildManifest(Config::E2B())), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::vector<KvOwnerSpec> specs,
      LoadPublishedKvSpecs(directory_, Config::E2B()));
  ASSERT_EQ(specs.size(), 15);
  for (int i = 0; i < static_cast<int>(specs.size()); ++i) {
    EXPECT_EQ(specs[i].owner, i);
    EXPECT_EQ(specs[i].num_heads, 1);
    EXPECT_EQ(specs[i].head_dim, (i + 1) % 5 == 0 ? 512 : 256);
    EXPECT_FLOAT_EQ(specs[i].key_scale, 0.03125f);
    EXPECT_FLOAT_EQ(specs[i].value_scale, 0.0625f);
  }
}

TEST_F(BundleLoaderTest, LoadsE4BMultiHeadOwnersOnlyWithCompactOptIn) {
  ASSERT_THAT(WriteManifest(BuildManifest(Config::E4B())), IsOk());
  EXPECT_THAT(LoadPublishedKvSpecs(directory_, Config::E4B()),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("E4B")));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::vector<KvOwnerSpec> specs,
      LoadPublishedKvSpecs(directory_, Config::E4B(), /*compact_int2=*/true));
  ASSERT_EQ(specs.size(), 24);
  for (int i = 0; i < static_cast<int>(specs.size()); ++i) {
    EXPECT_EQ(specs[i].owner, i);
    EXPECT_EQ(specs[i].num_heads, 2);
    EXPECT_EQ(specs[i].head_dim, (i + 1) % 6 == 0 ? 512 : 256);
  }
}

TEST_F(BundleLoaderTest, RejectsMissingMalformedAndTrailingData) {
  EXPECT_THAT(
      LoadPublishedKvSpecs(directory_, Config::E2B()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("cannot open")));
  const std::vector<std::pair<std::string, absl::string_view>> cases = {
      {std::string(), "manifest size"},
      {std::string("[]"), "invalid JSON object"},
      {std::string("{"), "invalid JSON object"},
      {absl::StrCat(BuildManifest(Config::E2B()), "garbage"), "trailing data"},
  };
  for (const auto& [text, expected_error] : cases) {
    SCOPED_TRACE(expected_error);
    ASSERT_THAT(WriteManifest(text), IsOk());
    EXPECT_THAT(LoadPublishedKvSpecs(directory_, Config::E2B()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr(expected_error)));
  }
}

TEST_F(BundleLoaderTest, RejectsIncompleteOrUnsupportedSchema) {
  const std::vector<std::pair<absl::string_view, absl::string_view>> cases = {
      {R"("schema_version":2)", R"("schema_version":3)"},
      {R"("schema_version":2)", R"("schema_version":2.5)"},
      {R"("status":"complete")", R"("status":"partial")"},
      {R"("unmapped_float_coefficients":[])",
       R"("unmapped_float_coefficients":["unknown"])"},
  };
  for (const auto& [before, after] : cases) {
    SCOPED_TRACE(after);
    ASSERT_THAT(WriteManifest(ReplaceInManifest(before, after)), IsOk());
    EXPECT_THAT(LoadPublishedKvSpecs(directory_, Config::E2B()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(BundleLoaderTest, RejectsArchitectureMismatch) {
  ASSERT_THAT(WriteManifest(ReplaceInManifest(R"("embed_dim":1536)",
                                              R"("embed_dim":1537)")),
              IsOk());
  EXPECT_THAT(LoadPublishedKvSpecs(directory_, Config::E2B()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("incorrect model config")));

  ASSERT_THAT(WriteManifest(BuildManifest(Config::E4B())), IsOk());
  EXPECT_THAT(
      LoadPublishedKvSpecs(directory_, Config::E2B(), /*compact_int2=*/true),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("model variant differ")));

  ASSERT_THAT(WriteManifest(BuildManifest(Config::E2B())), IsOk());
  Config unsupported = Config::E2B();
  unsupported.sliding_window_size = 8;
  EXPECT_THAT(LoadPublishedKvSpecs(directory_, unsupported),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("only supports")));
}

TEST_F(BundleLoaderTest, RejectsDuplicateOutOfRangeAndFractionalOwners) {
  for (absl::string_view replacement : {"13", "15", "-1", "0.5"}) {
    SCOPED_TRACE(replacement);
    ASSERT_THAT(
        WriteManifest(ReplaceInManifest(
            R"("owner":14)", absl::StrCat(R"("owner":)", replacement))),
        IsOk());
    EXPECT_THAT(LoadPublishedKvSpecs(directory_, Config::E2B()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(BundleLoaderTest, RejectsInvalidOrInexactQuantization) {
  for (absl::string_view scale : {"0", "-0.5", "0.1", "1e100"}) {
    SCOPED_TRACE(scale);
    ASSERT_THAT(
        WriteManifest(ReplaceInManifest(
            R"("key_scale":0.03125)", absl::StrCat(R"("key_scale":)", scale))),
        IsOk());
    EXPECT_THAT(LoadPublishedKvSpecs(directory_, Config::E2B()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("scale")));
  }
  ASSERT_THAT(WriteManifest(ReplaceInManifest(R"("zero_point":0)",
                                              R"("zero_point":1)")),
              IsOk());
  EXPECT_THAT(LoadPublishedKvSpecs(directory_, Config::E2B()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("zero point")));
}

TEST_F(BundleLoaderTest, RejectsIncorrectKeyAndTransposedValueTemplates) {
  const std::vector<std::pair<absl::string_view, absl::string_view>> cases = {
      {R"("head_dim":512,"zero_point")", R"("head_dim":256,"zero_point")"},
      {R"("key_shape_template":[1,1,"capacity",512])",
       R"("key_shape_template":[1,2,"capacity",512])"},
      {R"("key_shape_template":[1,1,"capacity",512])",
       R"("key_shape_template":[1,1,512])"},
      {R"("value_shape_template":[1,1,512,"capacity"])",
       R"("value_shape_template":[1,1,"capacity",512])"},
  };
  for (const auto& [before, after] : cases) {
    SCOPED_TRACE(after);
    ASSERT_THAT(WriteManifest(ReplaceInManifest(before, after)), IsOk());
    EXPECT_THAT(LoadPublishedKvSpecs(directory_, Config::E2B()),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(BundleLoaderTest, RejectsMissingTensorCoverageEvenForEmbeddingsOnly) {
  ASSERT_THAT(WriteManifest(BuildManifest(Config::E2B())), IsOk());
  for (bool embeddings_only : {false, true}) {
    SCOPED_TRACE(embeddings_only);
    EXPECT_THAT(LoadPublishedBundle(directory_, Config::E2B(), embeddings_only),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("tensor record count")));
  }
}

TEST_F(BundleLoaderTest, RejectsIncorrectCompactStorageTag) {
  ASSERT_THAT(
      WriteManifest(ReplaceInManifest("compact_int2_v1", "unknown_storage")),
      IsOk());
  EXPECT_THAT(
      LoadPublishedKvSpecs(directory_, Config::E2B(), /*compact_int2=*/true),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("compact INT2 storage")));
}

}  // namespace
}  // namespace litert::tensor::examples::experimental::gemma4::cpu
