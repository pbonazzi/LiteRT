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

#include "tensor/examples/utils/ring_buffer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::tensor::examples {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsEmpty;

using Mode = ContiguousRingBuffer<float>::Mode;

class ContiguousRingBufferTest : public ::testing::TestWithParam<Mode> {
 protected:
  void SetUp() override {
    if (GetParam() == Mode::kMirrored &&
        !RingBufferStorage::IsMirroredModeSupported()) {
      GTEST_SKIP() << "The mirrored mode isn't supported on this platform.";
    }
  }

  // Creates a buffer of `capacity` elements in the tested mode.
  template <class T = float>
  static ContiguousRingBuffer<T> Create(size_t capacity) {
    absl::StatusOr<ContiguousRingBuffer<T>> buffer =
        ContiguousRingBuffer<T>::Create(capacity, GetParam());
    ABSL_CHECK_OK(buffer);
    return *std::move(buffer);
  }
};

INSTANTIATE_TEST_SUITE_P(Modes, ContiguousRingBufferTest,
                         ::testing::Values(Mode::kMirrored, Mode::kCompacting),
                         [](const ::testing::TestParamInfo<Mode>& info) {
                           return info.param == Mode::kMirrored
                                      ? std::string("Mirrored")
                                      : std::string("Compacting");
                         });

TEST_P(ContiguousRingBufferTest, CreatesAnEmptyBuffer) {
  ContiguousRingBuffer<float> buffer = Create(5);

  EXPECT_EQ(buffer.mode(), GetParam());
  EXPECT_EQ(buffer.capacity(), 5);
  EXPECT_EQ(buffer.size(), 0);
  EXPECT_TRUE(buffer.empty());
  EXPECT_THAT(buffer.span(), IsEmpty());
}

TEST_P(ContiguousRingBufferTest, PushBackBelowCapacityKeepsEverything) {
  ContiguousRingBuffer<float> buffer = Create(5);

  buffer.PushBack({1, 2});
  buffer.PushBack({3});

  EXPECT_THAT(buffer.span(), ElementsAre(1, 2, 3));
}

TEST_P(ContiguousRingBufferTest, PushBackOverCapacityDropsTheOldest) {
  ContiguousRingBuffer<float> buffer = Create(3);

  buffer.PushBack({1, 2, 3});
  buffer.PushBack({4});
  EXPECT_THAT(buffer.span(), ElementsAre(2, 3, 4));

  buffer.PushBack({5, 6});
  EXPECT_THAT(buffer.span(), ElementsAre(4, 5, 6));
}

TEST_P(ContiguousRingBufferTest, PushBackLargerThanCapacityKeepsItsTail) {
  ContiguousRingBuffer<float> buffer = Create(3);
  buffer.PushBack({1});

  buffer.PushBack({2, 3, 4, 5, 6});

  EXPECT_THAT(buffer.span(), ElementsAre(4, 5, 6));
}

TEST_P(ContiguousRingBufferTest, ExtendBackReturnsTheNewElements) {
  ContiguousRingBuffer<float> buffer = Create(3);
  buffer.PushBack({1, 2, 3});

  absl::Span<float> new_elements = buffer.ExtendBack(2);
  new_elements[0] = 4;
  new_elements[1] = 5;

  EXPECT_EQ(new_elements.size(), 2);
  EXPECT_THAT(buffer.span(), ElementsAre(3, 4, 5));
}

TEST_P(ContiguousRingBufferTest, PopFrontAndClear) {
  ContiguousRingBuffer<float> buffer = Create(4);
  buffer.PushBack({1, 2, 3, 4});

  buffer.PopFront(3);
  EXPECT_THAT(buffer.span(), ElementsAre(4));

  buffer.Clear();
  EXPECT_TRUE(buffer.empty());

  buffer.PushBack({5, 6});
  EXPECT_THAT(buffer.span(), ElementsAre(5, 6));
}

TEST_P(ContiguousRingBufferTest, WrapsAroundManyTimes) {
  // Not a multiple of the page size, so the mirrored mode has more memory
  // than the capacity and the window wraps at a different place.
  constexpr size_t kCapacity = 1000;
  ContiguousRingBuffer<float> buffer = Create(kCapacity);
  std::deque<float> expected;
  float next = 0;

  for (int push = 0; push < 10000; ++push) {
    const size_t count = 1 + push % 37;
    std::vector<float> values(count);
    for (float& value : values) {
      value = next++;
    }
    buffer.PushBack(values);
    expected.insert(expected.end(), values.begin(), values.end());
    while (expected.size() > kCapacity) {
      expected.pop_front();
    }

    ASSERT_THAT(buffer.span(), ElementsAreArray(expected)) << "push " << push;
  }
}

TEST_P(ContiguousRingBufferTest, MatchesADequeOnRandomOperations) {
  constexpr size_t kCapacity = 777;
  ContiguousRingBuffer<int32_t> buffer = Create<int32_t>(kCapacity);
  std::deque<int32_t> expected;
  std::mt19937 rng(42);
  int32_t next = 0;

  for (int op = 0; op < 100000; ++op) {
    switch (rng() % 8) {
      case 0:
      case 1:
      case 2: {
        std::vector<int32_t> values(rng() % 64);
        std::iota(values.begin(), values.end(), next);
        next += values.size();
        buffer.PushBack(values);
        expected.insert(expected.end(), values.begin(), values.end());
        break;
      }
      case 3:
      case 4:
      case 5: {
        const size_t count = 1 + rng() % 64;
        absl::Span<int32_t> new_elements = buffer.ExtendBack(count);
        for (int32_t& value : new_elements) {
          value = next++;
          expected.push_back(value);
        }
        break;
      }
      case 6: {
        const size_t count = expected.empty() ? 0 : rng() % expected.size();
        buffer.PopFront(count);
        expected.erase(expected.begin(), expected.begin() + count);
        break;
      }
      default:
        if (rng() % 64 == 0) {
          buffer.Clear();
          expected.clear();
        }
        break;
    }
    while (expected.size() > kCapacity) {
      expected.pop_front();
    }

    ASSERT_EQ(buffer.size(), expected.size()) << "operation " << op;
    ASSERT_TRUE(std::equal(expected.begin(), expected.end(), buffer.data()))
        << "operation " << op;
  }
}

TEST_P(ContiguousRingBufferTest, PaddingAfterTheWindowIsReadable) {
  constexpr size_t kCapacity = 1024;  // 4 KiB: a multiple of the page size.
  ContiguousRingBuffer<float> buffer = Create(kCapacity);
  buffer.PushBack(std::vector<float>(kCapacity, 1.0f));

  // Pushing one element at a time moves the window through every position,
  // including the ones that end right before the end of the memory (with up to
  // 16 KiB pages).
  for (int push = 0; push < 8192; ++push) {
    buffer.PushBack({static_cast<float>(push)});
    // Reads the padding bytes, which must not crash (ASan or a segfault).
    const volatile unsigned char* padding =
        reinterpret_cast<const unsigned char*>(buffer.data() + buffer.size());
    unsigned sum = 0;
    for (size_t i = 0; i < ContiguousRingBuffer<float>::kReadablePaddingBytes;
         ++i) {
      sum += padding[i];
    }
    volatile unsigned sink = sum;
    (void)sink;
  }
  EXPECT_EQ(buffer.span().back(), 8191.0f);
}

// The pattern that a sliding window K/V cache of `kHeads` heads uses once it's
// full: the window holds `[kHeads, kWindow, kDim]` and each new token moves it
// by one token, then writes the new token of head `h` at `h * kWindow +
// kWindow - 1`. That slot held the dropped token of head `h + 1`.
TEST_P(ContiguousRingBufferTest, SlidesAMultiHeadWindowInPlace) {
  constexpr int kHeads = 2;
  constexpr int kWindow = 3;
  constexpr int kDim = 2;
  ContiguousRingBuffer<float> buffer = Create(kHeads * kWindow * kDim);
  // Value of element `d` of token `t` of head `h`.
  auto value = [](int h, int t, int d) { return 1000 * h + 10 * t + d; };
  std::vector<float> initial;
  for (int h = 0; h < kHeads; ++h) {
    for (int t = 0; t < kWindow; ++t) {
      for (int d = 0; d < kDim; ++d) {
        initial.push_back(value(h, t, d));
      }
    }
  }
  buffer.PushBack(initial);

  for (int t = kWindow; t < kWindow + 20; ++t) {
    buffer.ExtendBack(kDim);
    absl::Span<float> window = buffer.span();
    for (int h = 0; h < kHeads; ++h) {
      for (int d = 0; d < kDim; ++d) {
        window[(h * kWindow + kWindow - 1) * kDim + d] = value(h, t, d);
      }
    }

    std::vector<float> expected;
    for (int h = 0; h < kHeads; ++h) {
      for (int w = t - kWindow + 1; w <= t; ++w) {
        for (int d = 0; d < kDim; ++d) {
          expected.push_back(value(h, w, d));
        }
      }
    }
    ASSERT_THAT(buffer.span(), ElementsAreArray(expected)) << "token " << t;
  }
}

TEST_P(ContiguousRingBufferTest, MovesKeepTheElements) {
  ContiguousRingBuffer<float> buffer = Create(3);
  buffer.PushBack({1, 2, 3, 4});

  ContiguousRingBuffer<float> moved = std::move(buffer);
  EXPECT_THAT(moved.span(), ElementsAre(2, 3, 4));

  ContiguousRingBuffer<float> assigned = Create(1);
  assigned.PushBack({9});
  assigned = std::move(moved);
  EXPECT_THAT(assigned.span(), ElementsAre(2, 3, 4));

  assigned.PushBack({5});
  EXPECT_THAT(assigned.span(), ElementsAre(3, 4, 5));
}

TEST(ContiguousRingBufferCreateTest, RejectsAZeroCapacity) {
  EXPECT_THAT(ContiguousRingBuffer<float>::Create(0),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ContiguousRingBufferCreateTest, AutoModePrefersTheMirroredMode) {
  absl::StatusOr<ContiguousRingBuffer<float>> buffer =
      ContiguousRingBuffer<float>::Create(16);

  ASSERT_THAT(buffer, IsOk());
  EXPECT_EQ(buffer->mode(), RingBufferStorage::IsMirroredModeSupported()
                                ? Mode::kMirrored
                                : Mode::kCompacting);
}

}  // namespace
}  // namespace litert::tensor::examples
