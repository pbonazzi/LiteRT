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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_UTILS_RING_BUFFER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_UTILS_RING_BUFFER_H_

#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/utils/macros.h"

namespace litert::tensor::examples {

// Memory of a `ContiguousRingBuffer`, with positions and sizes in bytes.
//
// Use `ContiguousRingBuffer<T>` instead, which works with elements.
class RingBufferStorage {
 public:
  enum class Mode {
    // `kMirrored` when the platform supports it, `kCompacting` otherwise.
    kAuto,
    // The same memory is mapped twice back to back, so the live bytes are
    // always contiguous without ever being moved. Linux and Android only.
    kMirrored,
    // A buffer of twice the capacity. The live bytes are moved to its start
    // when they would run past its end, i.e. at most once every `capacity`
    // appended bytes.
    kCompacting,
  };

  // Number of bytes after the end of the live bytes that are always readable.
  //
  // Backends like XNNPACK may read a few bytes past the end of their inputs.
  // These bytes hold unspecified values.
  static constexpr size_t kReadablePaddingBytes = 64;

  // Returns true if `Mode::kMirrored` is available on this platform.
  static bool IsMirroredModeSupported();

  // Creates a storage for up to `capacity_bytes > 0` bytes.
  static absl::StatusOr<RingBufferStorage> Create(size_t capacity_bytes,
                                                  Mode mode);

  RingBufferStorage(RingBufferStorage&& other) noexcept;
  RingBufferStorage& operator=(RingBufferStorage&& other) noexcept;
  ~RingBufferStorage();

  // `kMirrored` or `kCompacting`, never `kAuto`.
  Mode mode() const { return mode_; }
  size_t size() const { return size_; }
  size_t capacity() const { return capacity_; }

  // Returns the first live byte.
  std::byte* data();
  const std::byte* data() const;

  // Appends `bytes <= capacity()` bytes with unspecified values, dropping the
  // oldest bytes to make room, and returns a pointer to the first new byte.
  std::byte* ExtendBack(size_t bytes);

  // Drops the `bytes <= size()` oldest bytes.
  void PopFront(size_t bytes);

  // Drops every byte.
  void Clear();

 private:
  RingBufferStorage(Mode mode, std::byte* base, size_t capacity,
                    size_t buffer_size, size_t allocation_size)
      : mode_(mode),
        base_(base),
        capacity_(capacity),
        buffer_size_(buffer_size),
        allocation_size_(allocation_size) {}

  // Unmaps or frees the memory.
  void Release();

  Mode mode_ = Mode::kCompacting;
  // kMirrored: start of a mapping of `buffer_size_` bytes of memory, mapped
  // again right after it, followed by one more page of it as padding.
  // kCompacting: start of a heap allocation.
  std::byte* base_ = nullptr;
  size_t capacity_ = 0;
  // kMirrored: size of the memory that is mapped twice (`capacity_` rounded up
  // to the page size). kCompacting: `2 * capacity_`, the bytes that the live
  // bytes can occupy before they are moved back to the start.
  size_t buffer_size_ = 0;
  // Size of the whole mapping or allocation that starts at `base_`.
  size_t allocation_size_ = 0;
  // Offset of the first live byte from `base_`. Below `buffer_size_` in the
  // mirrored mode.
  size_t start_ = 0;
  size_t size_ = 0;
};

// A fixed capacity ring buffer whose elements are always contiguous in memory
// and in insertion order: `data()[0]` is the oldest element and
// `data()[size() - 1]` the newest one.
//
// Pushing to a full buffer drops the oldest elements. In the mirrored mode,
// nothing is allocated or moved after creation: the same memory is mapped
// twice back to back, so the live elements never need to wrap around. The
// compacting mode moves them at most once every `capacity()` pushed elements.
//
// `T` must be trivially copyable and its size must be a power of two.
//
// Example: a window over the last 3 values.
//
//   ContiguousRingBuffer<float> window = ...Create(3);
//   window.PushBack({1, 2, 3, 4});  // window.span() == {2, 3, 4}
//   window.PushBack({5});           // window.span() == {3, 4, 5}
template <class T>
class ContiguousRingBuffer {
  static_assert(std::is_trivially_copyable_v<T>,
                "ContiguousRingBuffer elements must be trivially copyable.");
  static_assert((sizeof(T) & (sizeof(T) - 1)) == 0,
                "ContiguousRingBuffer element size must be a power of two.");

 public:
  using Mode = RingBufferStorage::Mode;

  // Number of bytes after the last element that are always readable. See
  // `RingBufferStorage::kReadablePaddingBytes`.
  static constexpr size_t kReadablePaddingBytes =
      RingBufferStorage::kReadablePaddingBytes;

  // Creates a buffer holding up to `capacity > 0` elements.
  static absl::StatusOr<ContiguousRingBuffer> Create(size_t capacity,
                                                     Mode mode = Mode::kAuto) {
    if (capacity == 0) {
      return absl::InvalidArgumentError(
          "ContiguousRingBuffer capacity must be positive.");
    }
    if (capacity > std::numeric_limits<size_t>::max() / 4 / sizeof(T)) {
      return absl::InvalidArgumentError(
          "ContiguousRingBuffer capacity is too large.");
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        RingBufferStorage storage,
        RingBufferStorage::Create(capacity * sizeof(T), mode));
    return ContiguousRingBuffer(std::move(storage));
  }

  ContiguousRingBuffer(ContiguousRingBuffer&&) noexcept = default;
  ContiguousRingBuffer& operator=(ContiguousRingBuffer&&) noexcept = default;

  // `kMirrored` or `kCompacting`, never `kAuto`.
  Mode mode() const { return storage_.mode(); }
  size_t size() const { return storage_.size() / sizeof(T); }
  size_t capacity() const { return storage_.capacity() / sizeof(T); }
  bool empty() const { return storage_.size() == 0; }

  T* data() { return reinterpret_cast<T*>(storage_.data()); }
  const T* data() const { return reinterpret_cast<const T*>(storage_.data()); }
  absl::Span<T> span() { return absl::Span<T>(data(), size()); }
  absl::Span<const T> span() const {
    return absl::Span<const T>(data(), size());
  }

  // Appends `values`, dropping the oldest elements to make room. Only the last
  // `capacity()` elements of `values` are kept if it holds more.
  void PushBack(absl::Span<const T> values) {
    if (values.size() > capacity()) {
      values.remove_prefix(values.size() - capacity());
    }
    if (values.empty()) {
      return;
    }
    absl::Span<T> new_elements = ExtendBack(values.size());
    std::memcpy(new_elements.data(), values.data(), values.size() * sizeof(T));
  }

  // Appends `count <= capacity()` elements with unspecified values, dropping
  // the oldest elements to make room, and returns them for the caller to fill.
  //
  // The returned span is invalidated by the next call to a non-const method.
  absl::Span<T> ExtendBack(size_t count) {
    return absl::Span<T>(
        reinterpret_cast<T*>(storage_.ExtendBack(count * sizeof(T))), count);
  }

  // Drops the `count <= size()` oldest elements.
  void PopFront(size_t count) { storage_.PopFront(count * sizeof(T)); }

  // Drops every element.
  void Clear() { storage_.Clear(); }

 private:
  explicit ContiguousRingBuffer(RingBufferStorage storage)
      : storage_(std::move(storage)) {}

  RingBufferStorage storage_;
};

}  // namespace litert::tensor::examples

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_UTILS_RING_BUFFER_H_
