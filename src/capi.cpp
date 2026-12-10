// pjrt's C interface for other packages: the implementations behind
// inst/include/pjrt/api.h, which holds the contract, and their registration
// with R. Only C types cross it. No C++ exception may escape, and no R error
// but R's own out-of-memory error in pjrt_c_buffer_wrap(): either would unwind
// through the caller's frames.

// Rcpp.h first: it sets R_NO_REMAP before including R's headers.
#include <Rcpp.h>

#define PJRT_C_API_IMPLEMENTATION
#include <memory>
#include <new>

#include "buffer.h"
#include "buffer_sexp.h"
#include "client.h"
#include "device.h"
#include "pjrt/api.h"
#include "pjrt_handle.h"

namespace {

// The object behind an external pointer of class `cls`, or nullptr. Read with
// R's own accessor: an Rcpp::XPtr would preserve and release the object, and
// the caller's argument list already protects it.
template <typename T>
T *checked_ptr(SEXP x, const char *cls) {
  if (TYPEOF(x) != EXTPTRSXP || !Rf_inherits(x, cls)) return nullptr;
  return static_cast<T *>(R_ExternalPtrAddr(x));
}

}  // namespace

extern "C" {

int pjrt_c_api_version(void) { return PJRT_C_API_VERSION; }

const PJRT_Api *pjrt_c_client_api(SEXP client) {
  auto *c = checked_ptr<rpjrt::PJRTClient>(client, "PJRTClient");
  return c == nullptr ? nullptr : c->api.get();
}

PJRT_Client *pjrt_c_client(SEXP client) {
  auto *c = checked_ptr<rpjrt::PJRTClient>(client, "PJRTClient");
  return c == nullptr ? nullptr : c->client.get();
}

PJRT_Device *pjrt_c_device(SEXP device) {
  auto *d = checked_ptr<rpjrt::PJRTDevice>(device, "PJRTDevice");
  return d == nullptr ? nullptr : d->device;
}

SEXP pjrt_c_buffer_wrap(SEXP client, PJRT_Buffer *buffer) {
  auto *c = checked_ptr<rpjrt::PJRTClient>(client, "PJRTClient");
  if (c == nullptr || buffer == nullptr) return R_NilValue;
  auto *wrapped = new (std::nothrow)
      rpjrt::PJRTBuffer(rpjrt::PJRTHandle<PJRT_Buffer>(), c->api);
  if (wrapped == nullptr) return R_NilValue;
  SEXP out = rpjrt::wrap_buffer(std::unique_ptr<rpjrt::PJRTBuffer>(wrapped));
  // Ownership passes last, so the caller keeps `buffer` on every failure,
  // including an R error above; nothing here allocates, so `out` needs no
  // protection.
  wrapped->buffer = rpjrt::make_pjrt_handle(c->api.get(), buffer);
  return out;
}

}  // extern "C"

// Casting each implementation to its typedef first makes a signature that
// drifts from inst/include/pjrt/api.h a compile error; void (*)(void) between
// the casts keeps -Wcast-function-type quiet.
#define PJRT_C_REGISTER(name)    \
  R_RegisterCCallable(           \
      "pjrt", #name,             \
      reinterpret_cast<DL_FUNC>( \
          reinterpret_cast<void (*)(void)>(static_cast<name##_ft>(&name))))

// Called from R_init_pjrt, which Rcpp attributes generates.
// [[Rcpp::init]]
void pjrt_register_c_api(DllInfo *) {
  PJRT_C_REGISTER(pjrt_c_api_version);
  PJRT_C_REGISTER(pjrt_c_client_api);
  PJRT_C_REGISTER(pjrt_c_client);
  PJRT_C_REGISTER(pjrt_c_device);
  PJRT_C_REGISTER(pjrt_c_buffer_wrap);
}
