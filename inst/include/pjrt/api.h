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
// period; PJRT_C_API_VERSION below says how a change is caught.
//
// Usage: add pjrt to Imports and LinkingTo, include this header (after Rcpp.h
// in Rcpp code), and call pjrt_c_api_init() before any other entry point,
// where an R error is safe (from C++, with no destructors live). It loads pjrt
// if it is not loaded yet and checks PJRT_C_API_VERSION. Calling it again is
// harmless.
//
// Call every entry point, pjrt_c_api_init() included, from R's main thread.
// Once pjrt_c_api_init() has returned, no entry point raises an R error or
// throws, so they are safe to call from C++ with live destructors; the one
// exception is R running out of memory in pjrt_c_buffer_wrap(). A call that
// fails returns NULL or R_NilValue.
//
// The PJRT_Api, PJRT_Client and PJRT_Device pointers belong to pjrt and stay
// valid for the session.

#ifndef PJRT_API_H
#define PJRT_API_H

// As Rcpp does: without R_NO_REMAP, Rinternals.h defines `length`, `error` and
// others as macros, which break C++ headers included after it.
#if defined(__cplusplus) && !defined(R_NO_REMAP)
#define R_NO_REMAP
#endif

#include <R_ext/Rdynload.h>
#include <Rinternals.h>

#include "xla/pjrt/c/pjrt_c_api.h"

// This interface's version, unrelated to the PJRT C API's own
// (PJRT_API_MAJOR, PJRT_API_MINOR). Bumped on every change to the entry points
// or their contract, except pjrt_c_api_version(), which keeps its name and
// signature in every release so that the check always runs.
// pjrt_c_api_init() requires the installed pjrt to report exactly this version,
// so once it has returned, every stub below resolves.
#define PJRT_C_API_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

// pjrt registers each implementation through its typedef, so a definition
// that drifts from these signatures fails to compile in pjrt.

// The interface version the installed pjrt provides.
typedef int (*pjrt_c_api_version_ft)(void);

// The PJRT C API of the plugin behind a PJRTClient, and the client's
// PJRT_Client. NULL if `client` is not a PJRTClient or no longer holds one, as
// after serialization.
typedef const PJRT_Api *(*pjrt_c_client_api_ft)(SEXP client);
typedef PJRT_Client *(*pjrt_c_client_ft)(SEXP client);

// The PJRT_Device behind a PJRTDevice. NULL if `device` is not a PJRTDevice or
// no longer holds one.
typedef PJRT_Device *(*pjrt_c_device_ft)(SEXP device);

// A PJRTBuffer object that takes ownership of `buffer`, which the caller must
// have made on pjrt_c_client(client); any other buffer is undefined behaviour.
// On success it is an ordinary pjrt buffer and the caller must not use
// `buffer` again. pjrt keeps nothing alive for its memory: a caller that lends
// PJRT host memory gets it back through PJRT's own events or callbacks.
//
// On failure the caller still owns `buffer`. The call returns R_NilValue if
// `client` is not a PJRTClient that holds a client, `buffer` is NULL or pjrt
// cannot allocate its buffer object, and raises an R error if R runs out of
// memory while making the object.
//
// The result is unprotected: protect it before the next allocation.
typedef SEXP (*pjrt_c_buffer_wrap_ft)(SEXP client, PJRT_Buffer *buffer);

#ifdef __cplusplus
}  // extern "C"
#endif

// pjrt defines PJRT_C_API_IMPLEMENTATION before including this header, to get
// the typedefs without the stubs, whose names its definitions use.
#ifndef PJRT_C_API_IMPLEMENTATION

// The cast goes through void (*)(void), which compilers accept as matching any
// function type, so a caller built with -Wextra gets no -Wcast-function-type.
#define PJRT_C_STUB(name, ret, params, args)                         \
  static inline ret name params {                                    \
    static name##_ft fn = NULL;                                      \
    if (fn == NULL) {                                                \
      fn = (name##_ft)(void (*)(void))R_GetCCallable("pjrt", #name); \
    }                                                                \
    return fn args;                                                  \
  }

PJRT_C_STUB(pjrt_c_api_version, int, (void), ())
PJRT_C_STUB(pjrt_c_client_api, const PJRT_Api *, (SEXP client), (client))
PJRT_C_STUB(pjrt_c_client, PJRT_Client *, (SEXP client), (client))
PJRT_C_STUB(pjrt_c_device, PJRT_Device *, (SEXP device), (device))
PJRT_C_STUB(pjrt_c_buffer_wrap, SEXP, (SEXP client, PJRT_Buffer *buffer),
            (client, buffer))

#undef PJRT_C_STUB

// Loads pjrt if needed and raises an R error unless it provides
// PJRT_C_API_VERSION; see Usage above.
static inline void pjrt_c_api_init(void) {
  SEXP pkg = PROTECT(Rf_mkString("pjrt"));
  SEXP call = PROTECT(Rf_lang2(Rf_install("loadNamespace"), pkg));
  Rf_eval(call, R_BaseEnv);
  UNPROTECT(2);
  const int have = pjrt_c_api_version();
  if (have != PJRT_C_API_VERSION) {
    Rf_error(
        "pjrt C interface version mismatch: this package was built against "
        "version %d, but the installed pjrt provides version %d. %s",
        PJRT_C_API_VERSION, have,
        have < PJRT_C_API_VERSION ? "Update pjrt."
                                  : "Reinstall this package from source.");
  }
}

#endif  // PJRT_C_API_IMPLEMENTATION

#endif  // PJRT_API_H
