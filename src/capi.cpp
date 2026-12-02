// pjrt's C interface for other packages: the implementations behind
// inst/include/pjrt/api.h, which holds the contract, and their registration
// with R.
//
// None of these raises an R error or lets a C++ exception escape: either would
// unwind through the caller's frames. A failure returns a sentinel and leaves a
// message in last_error().

// Rcpp.h first: it sets R_NO_REMAP before including R's headers.
#include <Rcpp.h>

#define PJRT_C_API_IMPLEMENTATION
#include <memory>
#include <new>
#include <string>

#include "buffer.h"
#include "buffer_sexp.h"
#include "client.h"
#include "device.h"
#include "pjrt/api.h"
#include "pjrt_handle.h"

namespace {

// Empty when the last call succeeded. Every entry point runs on R's thread.
std::string &last_error() {
  static std::string message;
  return message;
}

// The object behind an external pointer of class `cls`, or nullptr with a
// message. Read with R's own accessor: an Rcpp::XPtr would preserve and release
// the object, and the caller's argument list already protects it.
template <typename T>
T *checked_ptr(SEXP x, const char *cls) {
  if (TYPEOF(x) != EXTPTRSXP || !Rf_inherits(x, cls) ||
      R_ExternalPtrAddr(x) == nullptr) {
    last_error() = std::string("expected a ") + cls;
    return nullptr;
  }
  return static_cast<T *>(R_ExternalPtrAddr(x));
}

}  // namespace

extern "C" {

int pjrt_c_api_version(void) { return PJRT_C_API_VERSION; }

const char *pjrt_c_last_error(void) {
  return last_error().empty() ? nullptr : last_error().c_str();
}

const PJRT_Api *pjrt_c_client_api(SEXP client) {
  last_error().clear();
  auto *c = checked_ptr<rpjrt::PJRTClient>(client, "PJRTClient");
  return c == nullptr ? nullptr : c->api.get();
}

PJRT_Client *pjrt_c_client(SEXP client) {
  last_error().clear();
  auto *c = checked_ptr<rpjrt::PJRTClient>(client, "PJRTClient");
  return c == nullptr ? nullptr : c->client.get();
}

PJRT_Device *pjrt_c_device(SEXP device) {
  last_error().clear();
  auto *d = checked_ptr<rpjrt::PJRTDevice>(device, "PJRTDevice");
  return d == nullptr ? nullptr : d->device;
}

SEXP pjrt_c_buffer_wrap(SEXP client, PJRT_Buffer *buffer) {
  last_error().clear();
  auto *c = checked_ptr<rpjrt::PJRTClient>(client, "PJRTClient");
  if (c == nullptr) return R_NilValue;
  if (buffer == nullptr) {
    last_error() = "`buffer` must not be NULL";
    return R_NilValue;
  }
  // A nothrow new evaluates the constructor's arguments only once it has the
  // memory, so if it fails no handle owns `buffer` and the caller keeps it.
  auto *wrapped = new (std::nothrow)
      rpjrt::PJRTBuffer(rpjrt::make_pjrt_handle(c->api.get(), buffer), c->api);
  if (wrapped == nullptr) {
    last_error() = "out of memory";
    return R_NilValue;
  }
  return rpjrt::wrap_buffer(std::unique_ptr<rpjrt::PJRTBuffer>(wrapped));
}

}  // extern "C"

// Assigning each implementation to its typedef first makes a signature that
// drifts from inst/include/pjrt/api.h a compile error.
#define PJRT_C_REGISTER(name)                                          \
  do {                                                                 \
    name##_ft fn = &name;                                              \
    R_RegisterCCallable("pjrt", #name, reinterpret_cast<DL_FUNC>(fn)); \
  } while (0)

// Called from R_init_pjrt, which Rcpp attributes generates.
// [[Rcpp::init]]
void pjrt_register_c_api(DllInfo *dll) {
  (void)dll;
  PJRT_C_REGISTER(pjrt_c_api_version);
  PJRT_C_REGISTER(pjrt_c_last_error);
  PJRT_C_REGISTER(pjrt_c_client_api);
  PJRT_C_REGISTER(pjrt_c_client);
  PJRT_C_REGISTER(pjrt_c_device);
  PJRT_C_REGISTER(pjrt_c_buffer_wrap);
}
