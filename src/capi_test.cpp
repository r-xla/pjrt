// Test helpers for pjrt's C interface (inst/include/pjrt/api.h), exported for
// tests/testthat/test-capi.R; not part of pjrt's R API.
//
// This file includes the header as another package does, without
// PJRT_C_API_IMPLEMENTATION, so every call goes through a stub and
// R_GetCCallable: the tests cover the registration and the header as well as
// the implementations in capi.cpp.

#include <Rcpp.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "pjrt/api.h"

namespace {

// Blocks of host memory lent to PJRT that it has not given back yet.
std::atomic<int> live_blocks{0};

struct Lent {
  const PJRT_Api *api;
  void *block;
};

void destroy_error(const PJRT_Api *api, PJRT_Error *error) {
  PJRT_Error_Destroy_Args args{};
  args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  args.error = error;
  api->PJRT_Error_Destroy_(&args);
}

void stop_on_error(const PJRT_Api *api, PJRT_Error *error) {
  if (error == nullptr) return;
  PJRT_Error_Message_Args message{};
  message.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  message.error = error;
  api->PJRT_Error_Message_(&message);
  std::string text(message.message, message.message_size);
  destroy_error(api, error);
  Rcpp::stop(text);
}

void destroy_buffer(const PJRT_Api *api, PJRT_Buffer *buffer) {
  PJRT_Buffer_Destroy_Args args{};
  args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  args.buffer = buffer;
  stop_on_error(api, api->PJRT_Buffer_Destroy_(&args));
}

// PJRT is done with lent memory. It may call this on its own thread, so this
// must not touch R. It owns `error`.
void give_back(PJRT_Error *error, void *arg) {
  auto *lent = static_cast<Lent *>(arg);
  if (error != nullptr) destroy_error(lent->api, error);
  std::free(lent->block);
  delete lent;
  --live_blocks;
}

}  // namespace

// Called where an R error is safe: no destructors are live here.
// [[Rcpp::export(rng = false)]]
void impl_test_capi_init() { pjrt_c_api_init(); }

// Each entry point refuses `other`, wrap refuses a NULL buffer, and a client
// is accepted.
// [[Rcpp::export]]
Rcpp::LogicalVector impl_test_capi_refuses(SEXP client, SEXP other) {
  return Rcpp::LogicalVector::create(
      Rcpp::Named("client_api") = pjrt_c_client_api(other) == nullptr,
      Rcpp::Named("client") = pjrt_c_client(other) == nullptr,
      Rcpp::Named("device") = pjrt_c_device(other) == nullptr,
      Rcpp::Named("null_buffer") =
          pjrt_c_buffer_wrap(client, nullptr) == R_NilValue,
      Rcpp::Named("accepts_client") = pjrt_c_client(client) != nullptr);
}

// What another package does with the interface: an f32 buffer on `device`,
// made through `client`'s PJRT C API over host memory lent to PJRT (aliased
// when `alias`, copied once otherwise), handed to pjrt through `wrap_client`.
// The memory comes back through the buffer's done_with_host_buffer event. If
// the wrap is refused the buffer is still ours: return it, unwrapped, in an
// external pointer without a finalizer.
// [[Rcpp::export]]
SEXP impl_test_capi_lend_f32(SEXP client, SEXP device, std::vector<double> data,
                             bool alias, SEXP wrap_client) {
  const PJRT_Api *api = pjrt_c_client_api(client);
  PJRT_Client *pjrt_client = pjrt_c_client(client);
  PJRT_Device *pjrt_device = pjrt_c_device(device);
  if (api == nullptr || pjrt_client == nullptr || pjrt_device == nullptr) {
    Rcpp::stop("expected a PJRTClient and a PJRTDevice");
  }
  // Aliasing needs 64-byte alignment: over-allocate and round up, as pjrt
  // does for its own CPU buffers.
  void *block = std::malloc(data.size() * sizeof(float) + 63);
  if (block == nullptr) Rcpp::stop("out of memory");
  auto *memory =
      reinterpret_cast<float *>((reinterpret_cast<std::uintptr_t>(block) + 63) &
                                ~static_cast<std::uintptr_t>(63));
  std::copy(data.begin(), data.end(), memory);
  const int64_t dims[] = {static_cast<int64_t>(data.size())};

  PJRT_Client_BufferFromHostBuffer_Args args{};
  args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  args.client = pjrt_client;
  args.data = memory;
  args.type = PJRT_Buffer_Type_F32;
  args.dims = dims;
  args.num_dims = 1;
  args.host_buffer_semantics =
      alias ? PJRT_HostBufferSemantics_kImmutableZeroCopy
            : PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  args.device = pjrt_device;
  PJRT_Error *error = api->PJRT_Client_BufferFromHostBuffer_(&args);
  if (error != nullptr) {
    std::free(block);
    stop_on_error(api, error);
  }
  ++live_blocks;
  PJRT_Event_OnReady_Args ready{};
  ready.struct_size = PJRT_Event_OnReady_Args_STRUCT_SIZE;
  ready.event = args.done_with_host_buffer;
  ready.callback = give_back;
  ready.user_arg = new Lent{api, block};
  stop_on_error(api, api->PJRT_Event_OnReady_(&ready));
  PJRT_Event_Destroy_Args event{};
  event.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  event.event = args.done_with_host_buffer;
  stop_on_error(api, api->PJRT_Event_Destroy_(&event));

  if (alias) {
    PJRT_Buffer_UnsafePointer_Args pointer{};
    pointer.struct_size = PJRT_Buffer_UnsafePointer_Args_STRUCT_SIZE;
    pointer.buffer = args.buffer;
    stop_on_error(api, api->PJRT_Buffer_UnsafePointer_(&pointer));
    if (pointer.buffer_pointer != reinterpret_cast<std::uintptr_t>(memory)) {
      destroy_buffer(api, args.buffer);
      Rcpp::stop("PJRT copied the memory instead of aliasing it");
    }
  }

  SEXP out = pjrt_c_buffer_wrap(wrap_client, args.buffer);
  if (out == R_NilValue) {
    return R_MakeExternalPtr(args.buffer, R_NilValue, R_NilValue);
  }
  return out;
}

// Destroys a buffer that a refused wrap left with its caller.
// [[Rcpp::export]]
void impl_test_capi_destroy(SEXP client, SEXP unwrapped) {
  destroy_buffer(pjrt_c_client_api(client),
                 static_cast<PJRT_Buffer *>(R_ExternalPtrAddr(unwrapped)));
  R_ClearExternalPtr(unwrapped);
}

// [[Rcpp::export]]
int impl_test_capi_live_blocks() { return live_blocks; }
