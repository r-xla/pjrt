// Tests for pjrt's C interface (inst/include/pjrt/api.h).
//
// This file includes the header as another package does, without
// PJRT_C_API_IMPLEMENTATION, so every call goes through a stub and
// R_GetCCallable. The tests therefore cover the registration and the header,
// not only the implementations in capi.cpp. Exported for
// tests/testthat/test-capi.R; not part of pjrt's R API.

#include <Rcpp.h>

#include <cstdint>
#include <string>
#include <vector>

#include "pjrt/api.h"

namespace {

std::string last_error_or_empty() {
  const char *e = pjrt_c_last_error();
  return e == nullptr ? std::string() : std::string(e);
}

void stop_on_error(const PJRT_Api *api, PJRT_Error *error) {
  if (error == nullptr) return;
  PJRT_Error_Message_Args message{};
  message.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  message.error = error;
  api->PJRT_Error_Message_(&message);
  std::string text(message.message, message.message_size);
  PJRT_Error_Destroy_Args destroy{};
  destroy.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  destroy.error = error;
  api->PJRT_Error_Destroy_(&destroy);
  Rcpp::stop(text);
}

void destroy_buffer(const PJRT_Api *api, PJRT_Buffer *buffer) {
  PJRT_Buffer_Destroy_Args args{};
  args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  args.buffer = buffer;
  stop_on_error(api, api->PJRT_Buffer_Destroy_(&args));
}

}  // namespace

// The version in the header, the version pjrt registered, and whether
// pjrt_c_api_init() accepts them.
// [[Rcpp::export]]
Rcpp::List impl_capi_versions() {
  pjrt_c_api_init();
  return Rcpp::List::create(Rcpp::Named("header") = PJRT_C_API_VERSION,
                            Rcpp::Named("registered") = pjrt_c_api_version());
}

// Each entry point given an object it does not take returns its sentinel with
// a message; a call that succeeds clears the message.
// [[Rcpp::export]]
Rcpp::List impl_capi_errors(SEXP client, SEXP other) {
  const bool api = pjrt_c_client_api(other) == nullptr;
  const std::string api_message = last_error_or_empty();
  const bool client_ptr = pjrt_c_client(other) == nullptr;
  const std::string client_message = last_error_or_empty();
  const bool device = pjrt_c_device(other) == nullptr;
  const std::string device_message = last_error_or_empty();
  const bool wrap_client = pjrt_c_buffer_wrap(other, nullptr) == R_NilValue;
  const std::string wrap_client_message = last_error_or_empty();
  const bool wrap_buffer = pjrt_c_buffer_wrap(client, nullptr) == R_NilValue;
  const std::string wrap_buffer_message = last_error_or_empty();
  const bool ok = pjrt_c_client(client) != nullptr;
  const bool cleared = pjrt_c_last_error() == nullptr;
  return Rcpp::List::create(
      Rcpp::Named("client_api") = api,
      Rcpp::Named("client_api_message") = api_message,
      Rcpp::Named("client") = client_ptr,
      Rcpp::Named("client_message") = client_message,
      Rcpp::Named("device") = device,
      Rcpp::Named("device_message") = device_message,
      Rcpp::Named("wrap_client") = wrap_client,
      Rcpp::Named("wrap_client_message") = wrap_client_message,
      Rcpp::Named("wrap_buffer") = wrap_buffer,
      Rcpp::Named("wrap_buffer_message") = wrap_buffer_message,
      Rcpp::Named("ok") = ok, Rcpp::Named("cleared") = cleared);
}

// What another package does with the interface: make an f32 buffer from
// memory it owns, through the client's PJRT C API, release the memory once
// PJRT is done with it, and hand the buffer to pjrt.
// [[Rcpp::export]]
SEXP impl_capi_buffer_f32(SEXP client, SEXP device, std::vector<double> data,
                          std::vector<int64_t> dims) {
  const PJRT_Api *api = pjrt_c_client_api(client);
  PJRT_Client *pjrt_client = pjrt_c_client(client);
  PJRT_Device *pjrt_device = pjrt_c_device(device);
  if (api == nullptr || pjrt_client == nullptr || pjrt_device == nullptr) {
    Rcpp::stop(last_error_or_empty());
  }
  std::vector<float> host(data.begin(), data.end());

  PJRT_Client_BufferFromHostBuffer_Args args{};
  args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  args.client = pjrt_client;
  args.data = host.data();
  args.type = PJRT_Buffer_Type_F32;
  args.dims = dims.data();
  args.num_dims = dims.size();
  args.host_buffer_semantics =
      PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  args.device = pjrt_device;
  stop_on_error(api, api->PJRT_Client_BufferFromHostBuffer_(&args));

  // `host` must outlive PJRT's use of it.
  PJRT_Event_Await_Args await{};
  await.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  await.event = args.done_with_host_buffer;
  PJRT_Error *await_error = api->PJRT_Event_Await_(&await);
  PJRT_Event_Destroy_Args destroy{};
  destroy.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  destroy.event = args.done_with_host_buffer;
  api->PJRT_Event_Destroy_(&destroy);
  if (await_error != nullptr) {
    destroy_buffer(api, args.buffer);
    stop_on_error(api, await_error);
  }

  SEXP out = pjrt_c_buffer_wrap(client, args.buffer);
  if (out == R_NilValue) {
    const std::string message = last_error_or_empty();
    destroy_buffer(api, args.buffer);
    Rcpp::stop(message);
  }
  return out;
}
