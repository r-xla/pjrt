describe("poisson_series", {
  # The handler only exists on the host.
  skip_if(!is_cpu())

  # A reference that sums the series term by term in double precision. Where
  # lambda <= k this is lambda / (k + 1) + lambda^2 / ((k + 1)(k + 2)) + ...,
  # and elsewhere it is k / lambda + k (k - 1) / lambda^2 + ..., which has k
  # terms.
  ref_series <- function(k, lambda) {
    mapply(
      function(k, lambda) {
        s <- 0
        t <- 1
        j <- 0
        repeat {
          r <- if (lambda <= k) lambda / (k + j + 1) else max(k - j, 0) / lambda
          t <- t * r
          if (t <= s * 2^-60) {
            break
          }
          s <- s + t
          j <- j + 1
        }
        s
      },
      k,
      lambda
    )
  }
  k <- c(0, 0, 1, 3, 5, 10, 40, 100, 150, 1000, 1, 4, 10, 30, 90, 900)
  lambda <- c(0.5, 7, 1, 2.5, 0.1, 9, 33, 100, 120, 900, 3, 20, 40, 60, 130, 1200)
  # These values are exact in f32 as well, except for 0.1.
  k32 <- k
  lambda32 <- replace(lambda, 5, 0.125)

  # Calls the kernel. `dims` gives the shape of each operand, where integer()
  # is a scalar. The result has the shape of the larger one.
  series <- function(k, lambda, dtype, dims = list(length(k), length(lambda)), out_dtype = dtype, out_dims = NULL) {
    if (is.null(out_dims)) {
      out_dims <- if (length(dims[[1L]])) dims[[1L]] else dims[[2L]]
    }
    run_linalg(
      "poisson_series",
      inputs = list(k, lambda),
      in_specs = list(
        list(dims = dims[[1L]], dtype = dtype),
        list(dims = dims[[2L]], dtype = dtype)
      ),
      out_specs = list(list(dims = out_dims, dtype = out_dtype)),
      reversed = TRUE
    )[[1L]]
  }

  it("sums the upper series where lambda <= k and the lower one elsewhere", {
    expect_equal(c(series(k, lambda, "f64")), ref_series(k, lambda), tolerance = 1e-14)
    expect_equal(c(series(k32, lambda32, "f32")), ref_series(k32, lambda32), tolerance = 1e-6)
  })

  it("uses a scalar operand for every element and keeps the shape", {
    m <- matrix(c(0, 1, 5, 10, 2, 3), 2L)
    out <- series(m, 4, "f64", dims = list(c(2L, 3L), integer()))
    expect_equal(out, matrix(ref_series(c(m), 4), 2L), tolerance = 1e-14)
    out <- series(10, c(5, 8, 20), "f64", dims = list(integer(), 3L))
    expect_equal(c(out), ref_series(10, c(5, 8, 20)), tolerance = 1e-14)
  })

  it("is zero without terms, small for a tiny mean, and NaN for NaN", {
    out <- c(series(c(0, 5, NaN, 3), c(2, 1e-310, 1, NaN), "f64"))
    expect_identical(out[[1L]], 0)
    expect_true(out[[2L]] < 2^-1022)
    expect_true(all(is.nan(out[3:4])))
  })

  it("accepts operands without elements", {
    expect_length(series(numeric(), numeric(), "f64"), 0L)
  })

  it("gives an element the same result whatever its neighbours and the batch size", {
    # Some of these elements need many more terms than others, so neighbouring
    # lanes stop at different times. The large batch is also split across
    # several threads, and the odd length leaves a partial vector at the end.
    n <- 16 * 2000 + 7
    i <- rep_len(seq_along(k), n)
    for (dt in c("f32", "f64")) {
      alone <- vapply(seq_along(k), \(j) c(series(k32[[j]], lambda32[[j]], dt)), numeric(1L))
      expect_identical(c(series(k32[i], lambda32[i], dt)), alone[i], info = dt)
    }
  })

  it("rejects operands it cannot pair up and data types it does not support", {
    expect_error(series(1:3 + 0, 1:2 + 0, "f64"), "one element or as many as the result")
    expect_error(series(1, 1, "f64", out_dtype = "f32"), "share one data type")
    expect_error(series(1L, 1L, "i32"), "only supports f32 and f64")
  })
})
