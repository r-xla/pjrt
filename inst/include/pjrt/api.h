// pjrt's C interface for other packages' native code.
//
// A package that makes PJRT objects through the PJRT C API itself, for example
// a buffer over memory it owns, needs the PJRT_Api, PJRT_Client and
// PJRT_Device behind pjrt's objects, and a way to hand the result back to pjrt
// as a buffer object. It cannot call pjrt's C++: R packages do not export C++
// symbols. So pjrt registers a few C entry points with R_RegisterCCallable,
// and this header wraps each one in a stub that resolves it on first use.
//
// Experimental: the interface may change in any release, without a deprecation
// period. Each incompatible change bumps PJRT_C_API_VERSION, so a package built
// against an older pjrt stops at pjrt_c_api_init() with a message asking for a
// reinstall, instead of calling an entry point whose signature has changed.
//
// Usage: add pjrt to Imports and LinkingTo, include this header, and call
// pjrt_c_api_init() once pjrt is loaded and before the first other call. pjrt
// registers the interface when it loads, and Imports in DESCRIPTION alone does
// not load it before your package. Either import something from pjrt in your
// NAMESPACE (for example `importFrom(pjrt, pjrt_client)`) and call
// pjrt_c_api_init() from R_init_<yourpkg>, or call it on first use, after your
// R code has used pjrt. The second keeps pjrt out of processes that load your
// package but never use it.
//
// Only C types cross: SEXP, const char*, int, and the PJRT C API's own types
// from <xla/pjrt/c/pjrt_c_api.h>, which pjrt ships and this header includes.
//
// Errors. No entry point raises an R error or throws, so they are safe to call
// from C++ with live destructors. A call that fails returns NULL or R_NilValue
// and leaves a message in pjrt_c_last_error(), which returns NULL after a call
// that succeeded. The message belongs to pjrt and is overwritten by the next
// call. The one exception is R running out of memory while
// pjrt_c_buffer_wrap() allocates the buffer object, which raises an R error as
// any R allocation does.
//
// Lifetimes. The pointers returned for a client or device are owned by pjrt
// and stay valid as long as the client: pjrt keeps one client per platform for
// the session.

#ifndef PJRT_API_H
#define PJRT_API_H

// Without R_NO_REMAP, Rinternals.h defines `length`, `error` and others as
// macros, which break the C++ standard library when it is included afterwards.
#ifndef R_NO_REMAP
#define R_NO_REMAP
#endif

#include <R_ext/Rdynload.h>
#include <Rinternals.h>

#include "xla/pjrt/c/pjrt_c_api.h"

// Bumped on any incompatible change to the interface. pjrt_c_api_init()
// compares the version compiled into the caller with the one pjrt reports.
#define PJRT_C_API_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

// pjrt registers each implementation through its typedef, so a definition
// that drifts from these signatures fails to compile in pjrt.

typedef int (*pjrt_c_api_version_ft)(void);
// The last call's error message, or NULL if it succeeded.
typedef const char *(*pjrt_c_last_error_ft)(void);

// The PJRT C API of the plugin behind a PJRTClient, and the client's
// PJRT_Client. NULL if `client` is not a PJRTClient.
typedef const PJRT_Api *(*pjrt_c_client_api_ft)(SEXP client);
typedef PJRT_Client *(*pjrt_c_client_ft)(SEXP client);

// The PJRT_Device behind a PJRTDevice. NULL if `device` is not a PJRTDevice.
typedef PJRT_Device *(*pjrt_c_device_ft)(SEXP device);

// A PJRTBuffer object holding `buffer`, which the caller made through
// `client`'s PJRT C API. On success pjrt owns `buffer` and destroys it when
// the object is collected, as it does an execution's output. pjrt does not know
// where its memory lives, so it keeps nothing alive for it; a caller that
// lends PJRT host memory releases it through PJRT's own events. On failure,
// R_NilValue, and the caller still owns `buffer`.
//
// The result is unprotected: protect it before the next allocation.
typedef SEXP (*pjrt_c_buffer_wrap_ft)(SEXP client, PJRT_Buffer *buffer);

#ifdef __cplusplus
}  // extern "C"
#endif

// pjrt defines PJRT_C_API_IMPLEMENTATION before including this header, to get
// the typedefs without the stubs, whose names its definitions use.
#ifndef PJRT_C_API_IMPLEMENTATION

#define PJRT_C_STUB(name, ret, params, args)         \
  static inline ret name params {                    \
    static name##_ft fn = NULL;                      \
    if (fn == NULL) {                                \
      fn = (name##_ft)R_GetCCallable("pjrt", #name); \
    }                                                \
    return fn args;                                  \
  }

PJRT_C_STUB(pjrt_c_api_version, int, (void), ())
PJRT_C_STUB(pjrt_c_last_error, const char *, (void), ())
PJRT_C_STUB(pjrt_c_client_api, const PJRT_Api *, (SEXP client), (client))
PJRT_C_STUB(pjrt_c_client, PJRT_Client *, (SEXP client), (client))
PJRT_C_STUB(pjrt_c_device, PJRT_Device *, (SEXP device), (device))
PJRT_C_STUB(pjrt_c_buffer_wrap, SEXP, (SEXP client, PJRT_Buffer *buffer),
            (client, buffer))

#undef PJRT_C_STUB

// Checks that the installed pjrt provides the interface this package was
// compiled against, and raises an R error if it does not. Call it once, before
// any other call, from R_init_<yourpkg> or on first use (see Usage above), and
// only where an R error is safe.
static inline void pjrt_c_api_init(void) {
  const int have = pjrt_c_api_version();
  if (have != PJRT_C_API_VERSION) {
    Rf_error(
        "pjrt C API version mismatch: this package was built against version "
        "%d, but the installed pjrt provides version %d. Reinstall it against "
        "the installed pjrt.",
        PJRT_C_API_VERSION, have);
  }
}

#endif  // PJRT_C_API_IMPLEMENTATION

#endif  // PJRT_API_H
