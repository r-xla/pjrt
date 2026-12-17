// The `poisson_series` custom call, which sums the tail series of the Poisson
// distribution on the host. anvl calls it from nv_ppois() and nv_qpois(),
// because XLA takes a long time to compile the same loop.
//
// The operands are k and lambda. Each holds either a single element or as many
// elements as the result, and all three buffers share one data type, f32 or
// f64. We treat every buffer as a flat array, so the caller must give all of
// them the same layout. Element i of one then lines up with element i of the
// others.
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "ffi_common.h"
#include "ffi_handlers.h"
#include "ffi_thread_pool.h"
#include "poisson_kernels.h"

using namespace xla::ffi;

namespace rpjrt {

// We share the work between threads in blocks of this many elements. An element
// can need up to about 170 terms, each a division and a few multiplications, so
// even one block is plenty of work to pay for scheduling a task. The block size
// is a multiple of 16, the most lanes any CPU target has, so only the last
// block can end in a partial vector.
constexpr std::int64_t kSeriesBlock = 256;

template <typename T>
static Error poisson_series_impl(ThreadPool &pool, AnyBuffer k,
                                 AnyBuffer lambda, Result<AnyBuffer> out) {
  PoissonSeriesArgs<T> args;
  args.k = k.typed_data<T>();
  args.lambda = lambda.typed_data<T>();
  args.out = (*out).typed_data<T>();
  args.scalar_k = k.element_count() == 1;
  args.scalar_lambda = lambda.element_count() == 1;

  const std::int64_t n = (*out).element_count();
  const std::int64_t blocks = (n + kSeriesBlock - 1) / kSeriesBlock;
  return parallel_for(
      pool, blocks, pool.num_threads(), [&](std::int64_t b0, std::int64_t b1) {
        poisson_series(args, b0 * kSeriesBlock, std::min(b1 * kSeriesBlock, n));
        return Error::Success();
      });
}

static Error do_poisson_series(ThreadPool pool, AnyBuffer k, AnyBuffer lambda,
                               Result<AnyBuffer> out) {
  const DataType dt = (*out).element_type();
  if (k.element_type() != dt || lambda.element_type() != dt) {
    return Error::InvalidArgument(
        "poisson_series requires k, lambda and the result to share one data "
        "type");
  }
  const std::size_t n = (*out).element_count();
  for (const std::size_t m : {k.element_count(), lambda.element_count()}) {
    if (m != 1 && m != n) {
      return Error::InvalidArgument(
          "poisson_series requires k and lambda to have one element or as many "
          "as the result");
    }
  }
  if (n == 0) return Error::Success();
  PJRT_DISPATCH_FLOAT(dt, poisson_series_impl, pool, k, lambda, out);
}

XLA_FFI_DEFINE_HANDLER_EXPLICIT(
    poisson_series_handler, do_poisson_series,
    Ffi::Bind()
        .Ctx<ThreadPool>()   // XLA's intra-op threads
        .Arg<AnyBuffer>()    // k
        .Arg<AnyBuffer>()    // lambda
        .Ret<AnyBuffer>());  // the sums

XLA_FFI_Handler *get_poisson_series_handler() { return poisson_series_handler; }

}  // namespace rpjrt
