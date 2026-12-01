#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "device.h"
#include "event.h"
#include "pjrt_handle.h"
#include "xla/pjrt/c/pjrt_c_api.h"

namespace rpjrt {

class PJRTElementType {
 public:
  explicit PJRTElementType(PJRT_Buffer_Type type);

  PJRT_Buffer_Type get_type() const;

  int as_integer() const;

  std::string as_string() const;

 private:
  PJRT_Buffer_Type element_type_;
};

class PJRTMemory {
 public:
  PJRT_Memory* memory;
  PJRTMemory(PJRT_Memory* memory, std::shared_ptr<PJRT_Api> api);
  std::string debug_string();
  int id();
  std::string kind();
  std::string to_string();

 private:
  std::shared_ptr<PJRT_Api> api;
};

class PJRTBufferMemoryLayout {
 public:
  PJRT_Buffer_MemoryLayout layout;
  PJRTBufferMemoryLayout(PJRT_Buffer_MemoryLayout layout);
};

class PJRTBuffer {
  // Declared before `buffer`, whose deleter uses it (see pjrt_handle.h).
  std::shared_ptr<PJRT_Api> api;

 public:
  PJRTBuffer(PJRTHandle<PJRT_Buffer> buffer, std::shared_ptr<PJRT_Api> api);
  // Null once the buffer was donated to an Execute.
  PJRTHandle<PJRT_Buffer> buffer;
  ~PJRTBuffer();
  const std::vector<int64_t>& dimensions();
  std::unique_ptr<PJRTMemory> memory();
  std::unique_ptr<PJRTBufferMemoryLayout> memory_layout();
  PJRT_Buffer_Type element_type();
  std::unique_ptr<PJRTDevice> device();
  std::shared_ptr<PJRT_Api> get_api() const { return api; }
  // Copies the buffer into host_buffer in row-major or column-major order,
  // whatever the device layout. Returns event - caller must keep host_buffer
  // alive until event completes
  std::unique_ptr<PJRTEvent> buffer_to_host_async(
      std::span<uint8_t>& host_buffer, bool row_major);

  // Non-blocking check if the buffer's data is ready (uses
  // PJRT_Buffer_ReadyEvent)
  bool is_ready();

  // Block until the buffer's data is ready, then check for errors
  void await();

  // The event that fires once the buffer's data is ready, carrying the error
  // of the execution that produced the buffer, if that failed
  PJRTEvent ready_event();

  // Copy the buffer to a different device within the same client
  std::unique_ptr<PJRTBuffer> copy_to_device(PJRTDevice& dst_device);

  // True iff PJRT has dropped this buffer's device memory — i.e. it was
  // explicitly deleted or donated to an Execute. Queried right after Execute
  // to learn whether an aliased input was *actually* donated (see
  // impl_loaded_executable_execute). A null handle counts as deleted.
  bool is_deleted();

  // Drop the buffer's device memory now rather than when R collects the
  // buffer: PJRT_Buffer_Delete. The memory goes once the operations using it
  // have completed, which can be after this returns. The handle stays, because
  // it must still reach PJRT_Buffer_Destroy, so deleted_ is what turns away
  // every later use (see checked_buffer()). A no-op on a buffer that is already
  // deleted or was donated.
  void delete_memory();

  // Where the buffer's storage is, on a platform that can tell (the CPU can).
  std::uintptr_t address();

  // The raw addressable PJRT_Device* (unlike device(), which heap-allocates a
  // PJRTDevice wrapper). dtype, shape, and this device pointer are the buffer's
  // immutable metadata: element_type(), dimensions(), and device_ptr() read
  // them through the PJRT C API once and memoize (cache_meta), so repeated
  // reads on the dispatch hot path skip the C API entirely. On a deleted or
  // donated buffer all three raise, memoized or not.
  PJRT_Device* device_ptr();

 private:
  bool deleted_ = false;
  bool meta_cached_ = false;
  PJRT_Buffer_Type cached_type_;
  std::vector<int64_t> cached_dims_;
  PJRT_Device* cached_device_ = nullptr;
  void cache_meta();
  void read_meta();
  // Returns this->buffer, raising an R-level error if the underlying
  // PJRT handle has been invalidated by deletion or donation. Used by every
  // method that hands `this->buffer` to a PJRT C API call, so that operating
  // on such a buffer surfaces a clean error rather than a crash.
  PJRT_Buffer* checked_buffer() const;
};

}  // namespace rpjrt
