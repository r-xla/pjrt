// SIMD kernels for the Poisson distribution. Highway compiles them for every
// SIMD instruction set the CPU architecture has, and picks one at run time.
#pragma once

#include <stddef.h>

namespace rpjrt {

// The operands of a poisson_series() call. `k` and `lambda` each hold either a
// single element, which is used for every result, or one element per result.
template <typename T>
struct PoissonSeriesArgs {
  const T* k;
  const T* lambda;
  T* out;
  bool scalar_k;
  bool scalar_lambda;
};

// Sums the Poisson tail series for elements [begin, end) and writes the sums
// to `args.out`. The comment on series() in poisson_kernels.cpp explains the
// series.
void poisson_series(const PoissonSeriesArgs<float>& args, size_t begin,
                    size_t end);
void poisson_series(const PoissonSeriesArgs<double>& args, size_t begin,
                    size_t end);

}  // namespace rpjrt
