# Helper function to check scalar roundtrip
test_pjrt_scalar <- function(
  data,
  dtype = NULL,
  tolerance = testthat::testthat_tolerance()
) {
  stopifnot(is.atomic(data) && length(data) == 1)
  args <- list(data = data)
  args$dtype <- dtype
  buffer <- do.call(pjrt_scalar, args)

  expect_class(buffer, "PJRTBuffer")
  result <- as_array(buffer)
  testthat::expect_true(!is.array(result))

  # Check that scalar becomes 1D array with length 1
  testthat::expect_true(is.null(dim(result)))

  modify <- function(data) {
    data[1L] <- if (is.numeric(data)) {
      1L
    } else if (is.logical(data)) {
      !data[1L]
    } else {
      cli_abort("Unsupported data type: ", typeof(data))
    }
  }

  # i64/ui64 buffers materialize as bit64::integer64; coerce the expected value
  # so the equality check sees matching types.
  coerce_expected <- function(x) {
    if (identical(dtype, "i64") || identical(dtype, "ui64")) {
      bit64::as.integer64(x)
    } else {
      x
    }
  }

  # Test that modifying the original data doesn't change the buffer
  original_data <- data
  data[1L] <- modify(data)

  result_after_modification <- as_array(buffer)
  testthat::expect_equal(
    result_after_modification,
    coerce_expected(original_data),
    tolerance = tolerance
  )

  # Test that modifying the result doesn't persist when recreating from buffer
  result[1L] <- modify(result)

  result_recreated <- as_array(buffer)
  testthat::expect_equal(
    result_recreated,
    coerce_expected(original_data),
    tolerance = tolerance
  )

  TRUE
}

# Helper function to check buffer roundtrip
test_pjrt_buffer <- function(
  data,
  dtype = NULL,
  tolerance = testthat::testthat_tolerance()
) {
  args <- list(data = data)
  args$dtype <- dtype
  buffer <- do.call(pjrt_buffer, args)

  expect_class(buffer, "PJRTBuffer")
  result <- as_array(buffer)
  testthat::expect_true(is.array(result))

  data_arr <- as.array(data)

  testthat::expect_equal(result, data_arr, tolerance = tolerance)

  modify_first <- function(data) {
    data[1L] +
      if (is.numeric(data)) {
        1L
      } else if (is.logical(data)) {
        !data[1L]
      } else {
        cli_abort("Unsupported data type: ", typeof(data))
      }
  }

  # Check dimensions are preserved
  if (is.null(dim(data))) {
    # Vector should become 1D array
    testthat::expect_equal(dim(result), length(data))
  } else {
    # Array should preserve dimensions
    testthat::expect_equal(dim(result), dim(data))
  }

  # Test that modifying the original data doesn't change the buffer
  data[1L] <- modify_first(data)

  result_after_modification <- as_array(buffer)
  testthat::expect_equal(
    result_after_modification,
    data_arr,
    tolerance = tolerance
  )

  # Test that modifying the result doesn't persist when recreating from buffer
  result[1L] <- modify_first(result)

  result_recreated <- as_array(buffer)
  if (!is.null(tolerance)) {
    testthat::expect_equal(result_recreated, data_arr, tolerance = tolerance)
  } else {
    testthat::expect_equal(result_recreated, data_arr)
  }

  return(buffer)
}

test_that("dtype works for PJRTBuffer", {
  buf_f32 <- pjrt_buffer(1.0, dtype = "f32")
  expect_equal(dtype(buf_f32), xlamisc::as_dtype("f32"))

  buf_f64 <- pjrt_buffer(1.0, dtype = "f64")
  expect_equal(dtype(buf_f64), xlamisc::as_dtype("f64"))

  buf_i32 <- pjrt_buffer(1L, dtype = "i32")
  expect_equal(dtype(buf_i32), xlamisc::as_dtype("i32"))

  buf_i8 <- pjrt_buffer(1L, dtype = "i8")
  expect_equal(dtype(buf_i8), xlamisc::as_dtype("i8"))

  buf_pred <- pjrt_buffer(TRUE, dtype = "bool")
  expect_equal(dtype(buf_pred), xlamisc::as_dtype("bool"))

  buf_bool <- pjrt_buffer(TRUE, dtype = "bool")
  expect_equal(dtype(buf_bool), xlamisc::as_dtype("bool"))

  buf_ui8 <- pjrt_buffer(1L, dtype = "ui8")
  expect_equal(dtype(buf_ui8), xlamisc::as_dtype("ui8"))
})

test_that("pjrt_scalar roundtrip works for scalar data", {
  test_pjrt_scalar(TRUE)
  test_pjrt_scalar(FALSE)

  # Test integer scalar
  test_pjrt_scalar(42L)
  test_pjrt_scalar(-42L)
  test_pjrt_scalar(0L)
  test_pjrt_scalar(-1L, "i8")
  test_pjrt_scalar(2L, "i16")
  test_pjrt_scalar(100L, "i32")
  test_pjrt_scalar(-3L, "i64")
  test_pjrt_scalar(1L, "ui8")
  test_pjrt_scalar(2L, "ui16")
  test_pjrt_scalar(3L, "ui64")

  # Test double scalar
  test_pjrt_scalar(3.14, "f64")
  test_pjrt_scalar(-3, "f32")
})

test_that("pjrt_buffer roundtrip works for logical data", {
  # Test logical vector
  logical_vec <- array(c(TRUE, FALSE, TRUE, FALSE))
  test_pjrt_buffer(logical_vec)

  # Test logical matrix
  logical_matrix <- matrix(
    c(TRUE, FALSE, TRUE, FALSE, TRUE, FALSE),
    nrow = 2,
    ncol = 3
  )
  test_pjrt_buffer(logical_matrix)
})

test_that("pjrt_buffer roundtrip works for double data with different types", {
  # Test single precision (32-bit)
  data_32 <- c(1.0, -1.0, 0.0, 3.14159, -2.71828)
  test_pjrt_buffer(data_32, "f32", tolerance = 1e-6)

  # Test double precision (64-bit)
  data_64 <- c(1.0, -1.0, 0.0, 3.14159265359, -2.71828182846)
  test_pjrt_buffer(data_64, "f64", tolerance = 1e-12)

  # Test arrays with dimensions
  data_matrix <- matrix(c(1.1, 2.2, 3.3, 4.4), nrow = 2, ncol = 2)
  test_pjrt_buffer(data_matrix, "f32", tolerance = 1e-6)
})

test_that("pjrt_buffer roundtrip works for bf16 data", {
  # exactly representable in bfloat16, so no tolerance is needed
  test_pjrt_buffer(c(1.0, -1.0, 0.0, 0.5, 0.25), "bf16")
  test_pjrt_buffer(matrix(c(1.5, 2.25, -3.5, 4.75), nrow = 2), "bf16")
  test_pjrt_scalar(0.5, "bf16")
})

test_that("bf16 buffers materialize the exactly representable doubles", {
  # bfloat16 targets computed independently: 1/3 -> 0x3EAB = 0.333984375,
  # 0.1 -> 0x3DCD = 0.10009765625, 2^128 * (1 - 2^-8) = 0x7F7F is the largest
  # finite value, 2^128 * (1 - 2^-9) is the overflow midpoint and rounds (ties
  # to even, since 0x7F7F has an odd mantissa) to Inf, 2^-133 = smallest
  # subnormal.
  bf16_max <- 2^128 * (1 - 2^-8)
  input <- c(1, 0.5, 1 / 3, 0.1, bf16_max, 2^128 * (1 - 2^-9), 2^-133, -2.5, 0)
  expected <- c(
    1,
    0.5,
    0.333984375,
    0.10009765625,
    bf16_max,
    Inf,
    2^-133,
    -2.5,
    0
  )
  buf <- pjrt_buffer(input, dtype = "bf16")
  expect_equal(as.character(elt_type(buf)), "bf16")
  expect_identical(as_array(buf), array(expected))

  # integer data is accepted like for the other float dtypes
  buf_int <- pjrt_buffer(matrix(1:6, nrow = 2), dtype = "bf16")
  expect_equal(as.character(elt_type(buf_int)), "bf16")
  expect_identical(as_array(buf_int), matrix(as.double(1:6), nrow = 2))

  s <- pjrt_scalar(3.14159, dtype = "bf16")
  expect_identical(shape(s), integer())
  expect_identical(as_array(s), 3.140625)
})

test_that("doubles round to bf16 to nearest, ties to even, not via float", {
  # The double just below 1.01171875 must give 1.0078125. Rounding it through
  # float first lands exactly on 1.01171875, which is a bf16 midpoint and then
  # ties up to 1.015625 -- the double-rounding failure this test pins.
  expect_identical(
    as_array(pjrt_buffer(1.01171875 - 2^-52, dtype = "bf16")),
    array(1.0078125)
  )
  # The midpoint itself ties to even, which here means rounding up: 1.0078125
  # has an odd mantissa (0x3F81) and 1.015625 an even one (0x3F82).
  expect_identical(
    as_array(pjrt_buffer(1.01171875, dtype = "bf16")),
    array(1.015625)
  )

  # Ties to even at the subnormal boundary: 2^-134 is midway between 0 and the
  # smallest subnormal 2^-133 and rounds to the even neighbour 0; 1.5 * 2^-133
  # is midway between 2^-133 and 2^-132 and rounds to 2^-132.
  buf <- pjrt_buffer(c(2^-134, 1.5 * 2^-133), dtype = "bf16")
  expect_identical(as_array(buf), array(c(0, 2^-132)))
})

test_that("bf16 raw and empty buffers work", {
  empty <- pjrt_empty(dtype = "bf16", shape = c(0, 2))
  expect_identical(shape(empty), c(0L, 2L))
  expect_equal(as.character(elt_type(empty)), "bf16")

  # 0x3F80 = 1.0 and 0xBF00 = -0.5, as little-endian byte pairs
  raw_bytes <- as.raw(c(0x80, 0x3f, 0x00, 0xbf))
  buf <- pjrt_buffer(raw_bytes, dtype = "bf16", shape = 2L, row_major = TRUE)
  expect_identical(as_array(buf), array(c(1, -0.5)))
  expect_identical(as_raw(buf, row_major = TRUE), raw_bytes)

  expect_error(
    pjrt_buffer(
      as.raw(c(0, 0, 0)),
      dtype = "bf16",
      shape = 2L,
      row_major = TRUE
    ),
    "requires 4 bytes"
  )
})

test_that("a logical uploads at bf16 like the other float dtypes", {
  # A logical travels as.integer(), so TRUE/FALSE become 1/0 and NA becomes
  # NA_integer_, which widens to NaN as it does for f32.
  expect_equal(
    as_array(pjrt_buffer(c(TRUE, FALSE), dtype = "bf16")),
    array(c(1, 0), 2L)
  )
  expect_identical(as_array(pjrt_buffer(NA, dtype = "bf16")), array(NaN, 1L))
  expect_identical(
    as_array(pjrt_buffer(NA_integer_, dtype = "bf16")),
    array(NaN, 1L)
  )
})

test_that("dtype() on a bf16 buffer round-trips through xlamisc", {
  # xlamisc's dtype enum already names bf16, so the buffer-level dtype and the
  # xlamisc DataType agree.
  buf <- pjrt_buffer(1.5, dtype = "bf16")
  expect_equal(as.character(elt_type(buf)), "bf16")
  expect_identical(dtype(buf), xlamisc::as_dtype("bf16"))
  expect_identical(as_array(pjrt_buffer(1.5, dtype = xlamisc::as_dtype("bf16"))), array(1.5))
})

test_that("pjrt_buffer roundtrip works for f16 data", {
  # exactly representable in binary16, so no tolerance is needed
  test_pjrt_buffer(c(1.0, -1.0, 0.0, 0.5, 0.25), "f16")
  test_pjrt_buffer(matrix(c(1.5, 2.5, -3.5, 4.75), nrow = 2), "f16")
  test_pjrt_scalar(0.5, "f16")
})

test_that("f16 buffers materialize the exactly representable doubles", {
  # binary16 targets computed independently: 1/3 -> 0x3555 = 0.333251953125,
  # 0.1 -> 0x2E66 = 0.0999755859375, 65504 = largest finite value, 65520 is
  # the overflow midpoint and rounds (ties to even) to Inf, 2^-24 = smallest
  # subnormal
  input <- c(1, 0.5, 1 / 3, 0.1, 65504, 65520, 2^-24, -2.5, 0)
  expected <- c(
    1,
    0.5,
    0.333251953125,
    0.0999755859375,
    65504,
    Inf,
    2^-24,
    -2.5,
    0
  )
  buf <- pjrt_buffer(input, dtype = "f16")
  expect_equal(as.character(elt_type(buf)), "f16")
  expect_identical(as_array(buf), array(expected))

  # integer data is accepted like for the other float dtypes
  buf_int <- pjrt_buffer(matrix(1:6, nrow = 2), dtype = "f16")
  expect_equal(as.character(elt_type(buf_int)), "f16")
  expect_identical(as_array(buf_int), matrix(as.double(1:6), nrow = 2))

  s <- pjrt_scalar(3.14159, dtype = "f16")
  expect_identical(shape(s), integer())
  expect_identical(as_array(s), 3.140625)
})

test_that("doubles round to f16 to nearest, ties to even, not via float", {
  # 65519.999: rounding the double directly to binary16 gives 65504, but
  # rounding through float first lands exactly on 65520 (a float), which then
  # ties up to Inf -- the classic double-rounding failure this test pins.
  expect_identical(as_array(pjrt_buffer(65519.999, dtype = "f16")), array(65504))

  # ties to even at the subnormal boundary: 2^-25 is midway between 0 and
  # 2^-24 and rounds to the even neighbour 0; 1.5 * 2^-24 is midway between
  # 2^-24 and 2^-23 and rounds to 2^-23.
  buf <- pjrt_buffer(c(2^-25, 1.5 * 2^-24), dtype = "f16")
  expect_identical(as_array(buf), array(c(0, 2^-23)))
})

test_that("f16 raw and empty buffers work", {
  empty <- pjrt_empty(dtype = "f16", shape = c(0, 2))
  expect_identical(shape(empty), c(0L, 2L))
  expect_equal(as.character(elt_type(empty)), "f16")

  # 0x3C00 = 1.0 and 0xB800 = -0.5, as little-endian byte pairs
  raw_bytes <- as.raw(c(0x00, 0x3c, 0x00, 0xb8))
  buf <- pjrt_buffer(raw_bytes, dtype = "f16", shape = 2L, row_major = TRUE)
  expect_identical(as_array(buf), array(c(1, -0.5)))
  expect_identical(as_raw(buf, row_major = TRUE), raw_bytes)

  expect_error(
    pjrt_buffer(as.raw(c(0, 0, 0)), dtype = "f16", shape = 2L, row_major = TRUE),
    "requires 4 bytes"
  )
})

test_that("a logical uploads at f16 like the other float dtypes", {
  expect_equal(
    as_array(pjrt_buffer(c(TRUE, FALSE), dtype = "f16")),
    array(c(1, 0), 2L)
  )
  expect_identical(as_array(pjrt_buffer(NA, dtype = "f16")), array(NaN, 1L))
  expect_identical(
    as_array(pjrt_buffer(NA_integer_, dtype = "f16")),
    array(NaN, 1L)
  )
})

test_that("dtype() on an f16 buffer round-trips through xlamisc", {
  buf <- pjrt_buffer(1.5, dtype = "f16")
  expect_equal(as.character(elt_type(buf)), "f16")
  expect_identical(dtype(buf), xlamisc::as_dtype("f16"))
  expect_identical(as_array(pjrt_buffer(1.5, dtype = xlamisc::as_dtype("f16"))), array(1.5))
})

test_that("pjrt_buffer handles edge cases", {
  # Test empty vectors
  expect_error(pjrt_buffer(logical(0), shape = c(1, 4)), "but specified shape is")
  expect_error(pjrt_buffer(integer(0), shape = c(1, 4)), "but specified shape is")
  expect_error(pjrt_buffer(numeric(0), shape = c(1, 4)), "but specified shape is")
})

test_that("an NA an integer dtype does not reject travels to the device", {
  # NAs that are not rejected on the way in become dtype-specific bit patterns.
  # A double lands on NaN silently; an integer at i32 lands on INT_MIN, which
  # is the one case that warns.
  expect_no_error(pjrt_buffer(c(1, NA, 3)))
  expect_warning(pjrt_buffer(c(1L, NA_integer_, 3L)), "-2147483648")
  expect_warning(pjrt_scalar(NA_integer_), "-2147483648")

  # An upload takes no opt-in: what a dtype does with an NA is fixed by the
  # dtype, so there is no argument to pass.
  expect_error(pjrt_buffer(c(1, NA, 3), check = TRUE), "Unused argument")
})

test_that("as_array reports an i32 / i64 NA collision at every check level", {
  client <- pjrt_client("cpu")

  # i32: NA_integer_ bit pattern is INT_MIN (-2147483648). The upload warns
  # about exactly that; here we are testing the readback check instead.
  buf_i32 <- suppressWarnings(pjrt_buffer(NA_integer_, dtype = "i32"))
  expect_warning(res_i32 <- as_array(buf_i32), "distinguish from")
  expect_true(anyNA(res_i32))
  expect_true(anyNA(as_array(buf_i32, check = FALSE)))
  expect_error(as_array(buf_i32, check = "err"), "distinguish from")

  # i64: planting INT64_MIN.
  bytes_i64 <- as.raw(c(0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80))
  buf_i64 <- impl_client_buffer_from_raw(client, devices(client)[[1L]], bytes_i64, 1L, "i64")
  expect_warning(res_i64 <- as_array(buf_i64), "distinguish from")
  expect_true(anyNA(res_i64))
  expect_error(as_array(buf_i64, check = "err"), "distinguish from")

  # Clean buffers — no error.
  expect_no_error(as_array(pjrt_buffer(1:3, dtype = "i32"), check = "err"))
  expect_no_error(as_array(pjrt_buffer(1L, dtype = "i64"), check = "err"))
})

test_that("as_array check = \"err\" catches ui64 wrap (>= 2^63)", {
  client <- pjrt_client("cpu")
  # 2^63 wraps to INT64_MIN (negative integer64).
  bytes <- as.raw(c(0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80))
  buf <- impl_client_buffer_from_raw(client, devices(client)[[1L]], bytes, 1L, "ui64")
  expect_error(as_array(buf, check = "err"), "wrapped through")
})

test_that("as_array preserves the full ui32 range losslessly (no wrap)", {
  client <- pjrt_client("cpu")
  # Bit pattern 0x80000000 used to wrap to INT_MIN / NA_integer_ via signed
  # int32. ui32 now materializes as integer64 (53 bits of headroom over u32).
  bytes <- as.raw(c(0x00, 0x00, 0x00, 0x80))
  buf <- impl_client_buffer_from_raw(client, devices(client)[[1L]], bytes, 1L, "ui32")
  result <- as_array(buf, check = "err")
  expect_true(bit64::is.integer64(result))
  expect_equal(as.character(result), "2147483648")
})

test_that("as_array check is a no-op for float / bool / small-integer dtypes", {
  buf_f32 <- pjrt_buffer(c(1, NaN, 3), dtype = "f32")
  expect_no_error(as_array(buf_f32, check = "err"))

  buf_pred <- pjrt_buffer(c(TRUE, FALSE), dtype = "bool")
  expect_no_error(as_array(buf_pred, check = "err"))

  buf_i8 <- pjrt_buffer(c(-128L, 0L, 127L), dtype = "i8")
  expect_no_error(as_array(buf_i8, check = "err"))
})

test_that("pjrt_buffer preserves 3d dimensions", {
  # Test 3D array
  arr_3d <- array(1:24, dim = c(2, 3, 4))
  test_pjrt_buffer(arr_3d)
})

test_that("pjrt_buffer dispatches on integer64 to i64", {
  x <- c(
    bit64::as.integer64(c(1, 2^32, -2^40)),
    # Through character: as a double literal, 9223372036854775000 rounds up
    # past INT64_MAX and bit64 hands back NA_integer64_ instead.
    bit64::as.integer64("9223372036854775000")
  )
  buf <- pjrt_buffer(x)
  expect_equal(as.character(elt_type(buf)), "i64")
  expect_equal(shape(buf), 4L)
})

test_that("pjrt_buffer / as_array round-trip i64 with full 64-bit range", {
  x <- c(
    bit64::as.integer64(c(1, 2^32, -2^40)),
    # Through character: as a double literal, 9223372036854775000 rounds up
    # past INT64_MAX and bit64 hands back NA_integer64_ instead.
    bit64::as.integer64("9223372036854775000")
  )
  buf <- pjrt_buffer(x)
  # `x` carries an NA_integer64_ that bit64 could not represent, so the bit
  # pattern under test is the one the readback check reports; here we want it
  # back unremarked.
  back <- as_array(buf, check = FALSE)
  expect_s3_class(back, "integer64")
  expect_equal(as.character(back), as.character(x))
})

test_that("a double uploads at an integer dtype without a 32-bit intermediate", {
  # The double is converted straight to the target type: nothing narrows it to
  # an R integer on the way, so a value beyond the int32 range survives.
  expect_equal(
    as.character(as_array(pjrt_buffer(2^40, dtype = "i64"))),
    "1099511627776"
  )
  expect_equal(
    as.character(as_array(pjrt_buffer(c(2^40, 2^41), dtype = "ui64"))),
    c("1099511627776", "2199023255552")
  )
  expect_equal(
    as.character(as_array(pjrt_buffer(-2^40, dtype = "i64"))),
    "-1099511627776"
  )
  # Truncation toward zero, like as.integer(), and column-major like any other
  # pjrt_buffer() upload.
  expect_equal(
    as_array(pjrt_buffer(c(1.9, -3.7), dtype = "i32")),
    array(c(1L, -3L), 2L)
  )
  expect_equal(as_array(pjrt_buffer(200, dtype = "ui8")), array(200L, 1L))
  m <- matrix(c(2^40, 2, 3, 4), nrow = 2L)
  expect_equal(
    as.character(as_array(pjrt_buffer(m, dtype = "i64"))),
    as.character(m)
  )
})

test_that("a double uploads at every integer dtype", {
  # i8 / i16 / ui8 / ui16 materialize as an R integer; ui32 / i64 / ui64 as
  # integer64, so those are compared as character.
  expect_equal(
    as_array(pjrt_buffer(c(-128, 127), dtype = "i8")),
    array(c(-128L, 127L), 2L)
  )
  expect_equal(
    as_array(pjrt_buffer(c(-32768, 32767), dtype = "i16")),
    array(c(-32768L, 32767L), 2L)
  )
  expect_equal(as_array(pjrt_buffer(65535, dtype = "ui16")), array(65535L, 1L))
  # Beyond the int32 range, so it only survives without the 32-bit intermediate.
  expect_equal(
    as.character(as_array(pjrt_buffer(2^31, dtype = "ui32"))),
    "2147483648"
  )
  expect_equal(
    as.character(as_array(pjrt_buffer(2^32 - 1, dtype = "ui32"))),
    "4294967295"
  )
})

test_that("pjrt_scalar uploads a double at an integer dtype", {
  # The 0-d path shares the conversion but not the shape handling.
  buf <- pjrt_scalar(2^40, dtype = "i64")
  expect_equal(shape(buf), integer())
  expect_equal(as.character(as_array(buf)), "1099511627776")
  expect_equal(as_array(pjrt_scalar(-3.7, dtype = "i32")), -3L)
})

test_that("an integer and a double agree at an integer dtype", {
  # The integer path used to narrow by C++'s modular wrap -- 300L at "ui8"
  # stored 44 while 300 clamped to 0 -- so the R storage type of the input
  # changed what landed on the device. Now both are rejected with the same
  # message, and both are taken unchanged when they fit.
  expect_snapshot(pjrt_buffer(300L, dtype = "ui8"), error = TRUE)
  expect_snapshot(pjrt_buffer(300, dtype = "ui8"), error = TRUE)
  expect_snapshot(pjrt_buffer(200L, dtype = "i8"), error = TRUE)
  expect_snapshot(pjrt_buffer(200, dtype = "i8"), error = TRUE)
  expect_snapshot(pjrt_buffer(-5L, dtype = "ui32"), error = TRUE)
  expect_snapshot(pjrt_buffer(-5, dtype = "ui32"), error = TRUE)

  expect_equal(as_array(pjrt_buffer(127L, dtype = "i8")), array(127L, 1L))
  expect_equal(as_array(pjrt_buffer(127, dtype = "i8")), array(127L, 1L))
  expect_equal(as.character(as_array(pjrt_buffer(5L, dtype = "ui64"))), "5")
  expect_equal(as.character(as_array(pjrt_buffer(5, dtype = "ui64"))), "5")
})

test_that("a double an integer dtype cannot hold is rejected", {
  # Like torch.tensor(x, dtype=) and jnp.array(x, dtype=), the upload boundary
  # refuses a value the dtype cannot hold rather than clamping or wrapping it.
  # The message names the dtype and reports the rejected value exactly, rather
  # than rounding it to six digits.
  expect_snapshot(pjrt_buffer(1e30, dtype = "i64"), error = TRUE)
  expect_snapshot(pjrt_buffer(-1, dtype = "ui8"), error = TRUE)
  expect_snapshot(pjrt_buffer(300, dtype = "ui8"), error = TRUE)
  expect_snapshot(pjrt_buffer(2^31, dtype = "i32"), error = TRUE)
  expect_snapshot(pjrt_buffer(2^31 + 1000, dtype = "i32"), error = TRUE)
  expect_snapshot(pjrt_buffer(Inf, dtype = "i32"), error = TRUE)
  expect_snapshot(pjrt_buffer(NA_real_, dtype = "i64"), error = TRUE)
  expect_snapshot(pjrt_buffer(NaN, dtype = "i32"), error = TRUE)

  # The element is named only when there is a choice of element -- the
  # single-value messages above carry no "element" clause.
  expect_snapshot(pjrt_buffer(c(1, 300), dtype = "ui8"), error = TRUE)

  # An integer source is held to the same range, and to the same treatment of a
  # missing value, so NA_real_ and NA_integer_ agree too. i64 is wide enough to
  # hold INT_MIN and would otherwise store -2147483648, which
  # as_array(check = "err") cannot tell from real data.
  expect_snapshot(pjrt_buffer(-1L, dtype = "ui32"), error = TRUE)
  expect_snapshot(pjrt_buffer(NA_integer_, dtype = "ui8"), error = TRUE)
  expect_snapshot(pjrt_buffer(NA_integer_, dtype = "i64"), error = TRUE)
})

test_that("a double at the edge of an integer dtype's range is accepted", {
  # The range is tested on the truncated value, so a fraction below the first
  # unrepresentable integer still fits.
  expect_equal(as_array(pjrt_buffer(255.7, dtype = "ui8")), array(255L, 1L))
  expect_equal(as_array(pjrt_buffer(-0.5, dtype = "ui8")), array(0L, 1L))
  expect_equal(
    as_array(pjrt_buffer(2^31 - 1, dtype = "i32")),
    array(2147483647L, 1L)
  )
  expect_equal(
    as.character(as_array(pjrt_buffer(2^62, dtype = "i64"))),
    "4611686018427387904"
  )
  expect_equal(as_array(pjrt_buffer(-128.9, dtype = "i8")), array(-128L, 1L))
  # A floating-point dtype is not range-checked at all; it overflows to Inf.
  expect_equal(as_array(pjrt_buffer(1e300, dtype = "f32")), array(Inf, 1L))
  # An INTSXP uploads to i32 zero-copy, so NA_integer_ is the one missing value
  # that still travels through, as the sentinel as_array(check = "err") finds.
  expect_true(
    anyNA(as_array(
      suppressWarnings(pjrt_buffer(NA_integer_, dtype = "i32")),
      check = FALSE
    ))
  )
  expect_snapshot(
    as_array(
      suppressWarnings(pjrt_buffer(NA_integer_, dtype = "i32")),
      check = "err"
    ),
    error = TRUE
  )
})

test_that("NA_integer_ at i32 warns, being the one carried through", {
  expect_warning(pjrt_buffer(NA_integer_, dtype = "i32"), "-2147483648")
  expect_warning(pjrt_scalar(NA_integer_, dtype = "i32"), "-2147483648")
  # Several NAs still warn exactly once, and the message does not count them:
  # the check is an anyNA() that stops at the first one.
  expect_warning(
    pjrt_buffer(c(NA_integer_, 1L, NA_integer_)),
    "contains at least one .NA."
  )

  # The default dtype for an integer vector is i32, so the bare call warns too.
  expect_warning(pjrt_buffer(NA_integer_), "-2147483648")

  # Nothing to warn about when there is no NA, or at a dtype that rejects it.
  expect_no_warning(pjrt_buffer(1:3, dtype = "i32"))
  expect_no_warning(pjrt_buffer(NA_real_, dtype = "f64"))
})

test_that("a logical uploads at any element type, not just bool", {
  # The logical and integer entry points cross-dispatch, so a source type is no
  # longer tied to the element types that happen to be its natural target.
  expect_equal(
    as_array(pjrt_buffer(c(TRUE, FALSE), dtype = "i32")),
    array(c(1L, 0L), 2L)
  )
  expect_equal(
    as_array(pjrt_buffer(c(TRUE, FALSE), dtype = "f64")),
    array(c(1, 0), 2L)
  )
  expect_equal(as_array(pjrt_buffer(TRUE, dtype = "ui8")), array(1L, 1L))

  # It travels as.integer(), so NA follows the integer rules from there on.
  expect_warning(pjrt_buffer(NA, dtype = "i32"), "-2147483648")
  expect_snapshot(pjrt_buffer(NA, dtype = "ui8"), error = TRUE)

  # A dtype that does not exist still errors rather than being delegated away.
  expect_snapshot(pjrt_buffer(TRUE, dtype = "nope"), error = TRUE)
})

test_that("an integer uploads at bool, like a double does", {
  expect_equal(
    as_array(pjrt_buffer(c(0L, 1L, 2L), dtype = "bool")),
    array(c(FALSE, TRUE, TRUE), 3L)
  )
  expect_false(as_array(pjrt_scalar(0L, dtype = "bool")))
  expect_true(as_array(pjrt_scalar(1L, dtype = "bool")))
})

describe("a missing value at bool", {
  it("is rejected, whatever the source type it arrives as", {
    # bool is the one element type an LGLSXP reaches intact -- every other
    # dtype converts through as.integer() first, where NA_LOGICAL becomes the
    # NA_integer_ the integer check already rejects. An integer and a double
    # source converge on the same LGLSXP on their way to bool, so all three
    # are held to the same rule.
    expect_snapshot(pjrt_buffer(NA), error = TRUE)
    expect_snapshot(pjrt_buffer(c(TRUE, NA, FALSE)), error = TRUE)
    expect_snapshot(pjrt_scalar(NA), error = TRUE)
    expect_snapshot(pjrt_buffer(NA_integer_, dtype = "bool"), error = TRUE)
    expect_snapshot(pjrt_buffer(NA_real_, dtype = "bool"), error = TRUE)
    expect_snapshot(pjrt_buffer(c(TRUE, NA), dtype = "bool"), error = TRUE)
  })
})

test_that("NA_integer_ at a float dtype becomes NaN, as as.double() gives", {
  # INT_MIN is an ordinary value once widened, so it is translated rather than
  # cast: an f64 keeps R's NA payload, an f32 is too narrow and gets a NaN.
  expect_true(is.na(as_array(pjrt_buffer(NA_integer_, dtype = "f64"))))
  expect_true(is.na(as_array(pjrt_buffer(NA_integer_, dtype = "f32"))))
  expect_equal(
    as_array(pjrt_buffer(c(1L, NA_integer_, 3L), dtype = "f64")),
    array(c(1, NA, 3), 3L)
  )
  # Neither rejected nor warned about -- a float dtype has somewhere to put it.
  expect_no_warning(pjrt_buffer(NA_integer_, dtype = "f32"))
})

test_that("pjrt_scalar.integer64 round-trips a single 64-bit value", {
  x <- bit64::as.integer64("9223372036854775000")
  buf <- pjrt_scalar(x)
  expect_equal(shape(buf), integer())
  expect_equal(as.character(elt_type(buf)), "i64")

  back <- as_array(buf, check = FALSE)
  expect_s3_class(back, "integer64")
  expect_equal(as.character(back), as.character(x))

  expect_error(pjrt_scalar(bit64::as.integer64(c(1, 2))), "length 1")
})

test_that("pjrt_buffer.integer64 rejects non-i64/ui64 dtype", {
  expect_error(
    pjrt_buffer(bit64::as.integer64(1), dtype = "i32"),
    "only supports.*i64"
  )
})

describe("a missing bit64::integer64 value", {
  it("warns at i64, where INT64_MIN is R's own NA", {
    # NA_integer64_ is INT64_MIN and an integer64 vector uploads to i64
    # zero-copy, so the NA reaches the device as an ordinary
    # -9223372036854775808 and only looks like NA again once it is back in R.
    # That is the NA_integer_-at-i32 carve-out, one width up.
    expect_warning(buf <- pjrt_buffer(bit64::NA_integer64_), "-9223372036854775808")
    expect_equal(as.character(elt_type(buf)), "i64")
    expect_warning(back <- as_array(buf), "distinguish from")
    expect_true(is.na(back))

    expect_warning(
      pjrt_buffer(bit64::as.integer64(c(1, NA)), dtype = "i64"),
      "contains at least one .NA."
    )
    expect_warning(pjrt_scalar(bit64::NA_integer64_), "-9223372036854775808")
  })

  it("is rejected at ui64, which has no missing value to land on", {
    # Read unsigned, INT64_MIN is the ordinary value 2^63, so an NA would
    # arrive as real data rather than as a missing one. Nothing legitimate is
    # turned away: bit64 cannot express 2^63 either -- that bit pattern *is*
    # NA_integer64_.
    expect_snapshot(pjrt_buffer(bit64::NA_integer64_, dtype = "ui64"), error = TRUE)
    expect_snapshot(
      pjrt_buffer(bit64::as.integer64(c(1, NA)), dtype = "ui64"),
      error = TRUE
    )
    expect_snapshot(pjrt_scalar(bit64::NA_integer64_, dtype = "ui64"), error = TRUE)
  })
})

test_that("ui64 buffers also materialize as integer64", {
  # bit64::integer64 is signed; ui64 -> integer64 preserves bit pattern but
  # values >= 2^63 will appear as negative integer64.
  buf <- pjrt_buffer(c(0L, 1L, 100L), dtype = "ui64")
  back <- as_array(buf)
  expect_s3_class(back, "integer64")
  expect_equal(as.character(back), c("0", "1", "100"))
})

test_that("pjrt_buffer / as_array round-trip ui64 with full 64-bit range", {
  x <- c(
    bit64::as.integer64(c(0, 1, 2^32, -2^40)),
    bit64::as.integer64("9223372036854775000")
  )
  dim(x) <- 5L
  buf <- pjrt_buffer(x, dtype = "ui64")
  expect_equal(as.character(elt_type(buf)), "ui64")
  expect_equal(as_array(buf, check = FALSE), x)
})

test_that("raw", {
  sample_signed <- function(precision, shape) {
    precision <- as.integer(precision)
    lower <- as.integer(-2^(precision - 1))
    upper <- as.integer(2^(precision - 1) - 1)
    array(
      sample(seq(lower, upper), prod(shape), replace = TRUE),
      dim = shape
    )
  }
  sample_unsigned <- function(precision, shape) {
    array(
      sample(seq(0, 2^(precision) - 1), prod(shape), replace = TRUE),
      dim = shape
    )
  }
  # Because powers are floating point operations we sample from a bit below the
  # available range to ensure that we stay within as we otherwise get overflows
  test_cases <- list(
    f32 = list(data = matrix(runif(4), nrow = 2), dtype = "f32"),
    f64 = list(data = matrix(runif(6), nrow = 3), dtype = "f64"),

    i8 = list(data = sample_signed(6, c(3, 2)), dtype = "i8"),
    i16 = list(data = sample_signed(14, c(4, 3)), dtype = "i16"),
    i32 = list(data = sample_signed(30, c(4, 3, 1)), dtype = "i32"),
    i64 = list(data = sample_signed(30, c(2, 3, 7)), dtype = "i64"),

    ui8 = list(data = sample_unsigned(6, c(1, 1)), dtype = "ui8"),
    ui16 = list(data = sample_unsigned(14, c(2, 1)), dtype = "ui16"),
    ui32 = list(data = sample_unsigned(30, c(2, 2, 2)), dtype = "ui32"),
    ui64 = list(data = sample_unsigned(30, c(2, 1, 2, 1)), dtype = "ui64"),

    bool = list(
      data = matrix(c(TRUE, FALSE, TRUE, FALSE), nrow = 2),
      dtype = "bool"
    )
  )

  for (test_name in names(test_cases)) {
    test_case <- test_cases[[test_name]]
    original_data <- test_case$data
    dtype <- test_case$dtype

    # Full roundtrip: R → PJRT buffer → raw → PJRT buffer → R
    buf1 <- pjrt_buffer(original_data, dtype = dtype)
    raw_data <- as_raw(buf1, row_major = FALSE)
    buf2 <- pjrt_buffer(
      raw_data,
      dtype = dtype,
      shape = dim(original_data),
      row_major = FALSE
    )
    roundtrip_data <- as_array(buf2)

    # Compare original with roundtrip
    if (dtype %in% c("f32", "f64")) {
      expect_equal(roundtrip_data, original_data, tolerance = 1e-6)
    } else if (dtype %in% c("i64", "ui64")) {
      # 64-bit integer buffers materialize as bit64::integer64 — array() drops
      # the class, so compare the unboxed bit pattern via as.character().
      expect_equal(
        as.character(roundtrip_data),
        as.character(bit64::as.integer64(as.vector(original_data)))
      )
      expect_equal(dim(roundtrip_data), dim(original_data))
    } else {
      expect_equal(roundtrip_data, original_data)
    }
  }
})

test_that("roundtrip tests for scalars", {
  test_scalars <- list(
    f32 = 3.14,
    f64 = 3.14159265359,
    i32 = 42L,
    ui8 = 255L,
    bool = TRUE
  )

  for (dtype in names(test_scalars)) {
    original <- test_scalars[[dtype]]

    buf1 <- pjrt_scalar(original, dtype = dtype)
    raw_data <- as_raw(buf1, row_major = FALSE)
    buf2 <- pjrt_scalar(raw_data, dtype = dtype)
    roundtrip <- as_array(buf2)

    if (dtype %in% c("f32", "f64")) {
      expect_equal(
        roundtrip,
        original,
        tolerance = 1e-6,
        info = paste("Scalar roundtrip failed for type:", type)
      )
    } else {
      expect_equal(
        roundtrip,
        original,
        info = paste("Scalar roundtrip failed for type:", type)
      )
    }
  }
})

test_that("dtype returns correct data types", {
  # Test logical buffer
  logical_data <- c(TRUE, FALSE, TRUE)
  buffer <- pjrt_buffer(logical_data)
  x <- elt_type(buffer)
  expect_true(is_elt_type(x))
  expect_equal(as.character(x), "bool")

  # Test integer buffer (signed 32-bit)
  integer_data <- c(1L, 2L, 3L)
  buffer <- pjrt_buffer(integer_data, "i32")
  x <- elt_type(buffer)
  expect_true(is_elt_type(x))
  expect_equal(as.character(x), "i32")

  # Test unsigned integer buffer (8-bit)
  buffer <- pjrt_buffer(integer_data, "ui8")
  x <- elt_type(buffer)
  expect_true(is_elt_type(x))
  expect_equal(as.character(x), "ui8")

  # Test double buffer (32-bit)
  double_data <- c(1.1, 2.2, 3.3)
  buffer <- pjrt_buffer(double_data, "f32")
  x <- elt_type(buffer)
  expect_true(is_elt_type(x))
  expect_equal(as.character(x), "f32")

  # Test double buffer (64-bit)
  buffer <- pjrt_buffer(double_data, "f64")
  x <- elt_type(buffer)
  expect_true(is_elt_type(x))
  expect_equal(as.character(x), "f64")

  # Test scalar buffer
  scalar_data <- 42L
  buffer <- pjrt_scalar(scalar_data)
  x <- elt_type(buffer)
  expect_true(is_elt_type(x))
  expect_equal(as.character(x), "i32")
})

test_that("R layout and PJRT layout (2D)", {
  path <- system.file("programs/jax-stablehlo-subset-2d.mlir", package = "pjrt")
  program <- pjrt_program(path = path, format = "mlir")
  executable <- pjrt_compile(program)
  x <- matrix(c(1, 2, 3, 4), nrow = 2, ncol = 2)
  x_buf <- pjrt_buffer(x)
  check <- function(i1, i2) {
    i1_buf <- pjrt_scalar(i1, "i32")
    i2_buf <- pjrt_scalar(i2, "i32")

    result <- as_array(pjrt_execute(executable, x_buf, i1_buf, i2_buf))
    expect_equal(x[i1 + 1, i2 + 1], result)
  }
  check(0L, 0L)
  check(0L, 1L)
  check(1L, 0L)
  check(1L, 1L)
})

test_that("R layout and PJRT layout (3D)", {
  path <- system.file("programs/jax-stablehlo-subset-3d.mlir", package = "pjrt")
  program <- pjrt_program(path = path, format = "mlir")
  executable <- pjrt_compile(program)
  x <- array(as.double(1:24), dim = c(2, 3, 4))
  x_buf <- pjrt_buffer(x)

  check <- function(i1, i2, i3) {
    i1_buf <- pjrt_scalar(i1, "i32")
    i2_buf <- pjrt_scalar(i2, "i32")
    i3_buf <- pjrt_scalar(i3, "i32")

    result <- as_array(
      pjrt_execute(
        executable,
        x_buf,
        i1_buf,
        i2_buf,
        i3_buf
      )
    )
    expect_equal(x[i1 + 1, i2 + 1, i3 + 1], result)
  }
  for (i1 in 0:1) {
    for (i2 in 0:2) {
      for (i3 in 0:3) {
        check(i1, i2, i3)
      }
    }
  }

  # slicing also works (internal optimization w.r.t. transposition)
  path <- system.file(
    "programs/jax-stablehlo-slice-column-keep.mlir",
    package = "pjrt"
  )
  program <- pjrt_program(path = path, format = "mlir")
  executable <- pjrt_compile(program)
  x <- array(as.double(1:12), dim = c(3, 4))
  x_buf <- pjrt_buffer(x)
  i1 <- 1L
  i1_buf <- pjrt_scalar(i1, "i32")
  result <- as_array(pjrt_execute(executable, x_buf, i1_buf))
  expect_equal(x[, i1 + 1, drop = FALSE], result)

  path <- system.file(
    "programs/jax-stablehlo-slice-column-drop.mlir",
    package = "pjrt"
  )
  program <- pjrt_program(path = path, format = "mlir")
  executable <- pjrt_compile(program)
  result <- as_array(pjrt_execute(executable, x_buf, i1_buf))
  expect_equal(array(x[, i1 + 1], dim = 3L), result)
})

test_that("buffer <-> raw: row_major parameter", {
  types <- list(
    list(pjrt_type = "ui8", rtype = "integer"),
    list(pjrt_type = "ui16", rtype = "integer"),
    list(pjrt_type = "ui32", rtype = "integer"),
    list(pjrt_type = "ui64", rtype = "integer"),
    list(pjrt_type = "i8", rtype = "integer"),
    list(pjrt_type = "i16", rtype = "integer"),
    list(pjrt_type = "i32", rtype = "integer"),
    list(pjrt_type = "i64", rtype = "integer"),
    list(pjrt_type = "f32", rtype = "double"),
    list(pjrt_type = "f64", rtype = "double"),
    list(pjrt_type = "i32", rtype = "integer"),
    list(pjrt_type = "i64", rtype = "integer"),
    list(pjrt_type = "bool", rtype = "logical")
  )

  check <- function(pjrt_type, rtype) {
    data_raw <- as.raw(1:6)

    ## pjrt_buffer()

    # buf1: [1, 2, 3, 4, 5, 6] that represents [[1, 2], [3, 4], [5, 6]]
    buf1 <- pjrt_buffer(
      data_raw,
      dtype = "ui8",
      row_major = TRUE,
      shape = c(3, 2)
    )
    # buf2: [1, 2, 3, 4, 5, 6] that represents [[1, 3, 5], [2, 4, 6]]
    buf2 <- pjrt_buffer(
      data_raw,
      dtype = "ui8",
      row_major = FALSE,
      shape = c(2, 3)
    )

    # we send both back as they are, i.e. using the correct metadata
    raw1 <- array(as_raw(buf1, row_major = FALSE), dim = c(3, 2))
    raw2 <- array(as_raw(buf2, row_major = FALSE), dim = c(2, 3))
    expect_equal(raw1, t(raw2))

    ## as_raw()

    # buf: [1, 2, 3, 4, 5, 6] that represents [[1, 3, 5], [2, 4, 6]]
    buf <- pjrt_buffer(
      data_raw,
      dtype = "ui8",
      row_major = FALSE,
      shape = c(2, 3)
    )
    # this will return it as-is
    raw1 <- array(as_raw(buf, row_major = FALSE), dim = c(2, 3))
    # this will transpose it
    raw2 <- array(as_raw(buf, row_major = TRUE), dim = c(3, 2))
    expect_equal(raw1, t(raw2))
  }

  for (type in types) {
    check(type$pjrt_type, type$rtype)
  }
})

# `x` with its axes reversed, as aperm() does, for any R array: aperm() drops
# the class of a bit64::integer64.
rev_axes <- function(x) {
  if (length(dim(x)) < 2L) {
    return(x)
  }
  out <- x[as.vector(aperm(array(seq_along(x), dim(x))))]
  dim(out) <- rev(dim(x))
  out
}

# Every route an upload takes: R's own bytes (f64, i32, i64, ui64), a
# conversion, and an R type that is first converted to another (a double at an
# integer dtype, a logical at a numeric one).
reversal_cases <- list(
  list(dtype = "f32", values = function(n) seq_len(n) / 4),
  list(dtype = "f64", values = function(n) seq_len(n) / 4),
  list(dtype = "f16", values = function(n) seq_len(n) / 4),
  list(dtype = "bf16", values = function(n) seq_len(n) / 4),
  list(dtype = "i8", values = function(n) as.double(seq_len(n))),
  list(dtype = "f64", values = function(n) seq_len(n)),
  list(dtype = "i32", values = function(n) seq_len(n)),
  list(dtype = "ui8", values = function(n) seq_len(n)),
  list(dtype = "bool", values = function(n) seq_len(n) %% 3L == 0L),
  list(dtype = "i32", values = function(n) seq_len(n) %% 3L == 0L),
  list(dtype = "i64", values = function(n) bit64::as.integer64(seq_len(n)) + bit64::as.integer64(2)^40L),
  list(dtype = "ui64", values = function(n) bit64::as.integer64(seq_len(n)) + bit64::as.integer64(2)^40L)
)

# Ranks 0 to 4, with size-0 axes.
reversal_shapes <- list(integer(), 5L, c(2L, 3L), c(2L, 3L, 4L), c(2L, 1L, 3L, 2L), c(0L, 3L), c(2L, 0L, 4L))

# Calls `f(x, dtype, shape)` for an R array `x` of each case and shape.
for_reversal_cases <- function(f) {
  for (case in reversal_cases) {
    for (shape in reversal_shapes) {
      x <- case$values(prod(shape))
      if (length(shape)) {
        dim(x) <- shape
      }
      f(x, case$dtype, shape)
    }
  }
}

describe("pjrt_buffer(row_major = TRUE)", {
  it("reads the data in row-major order into the shape", {
    buf <- pjrt_buffer(as.double(1:6), shape = c(2L, 3L), row_major = TRUE)
    expect_equal(as_array(buf), matrix(1:6, 2L, 3L, byrow = TRUE))
  })

  it("stores an R array with its axes reversed", {
    for_reversal_cases(function(x, dtype, shape) {
      buf <- pjrt_buffer(x, dtype = dtype, shape = rev(shape), row_major = TRUE)
      expect_identical(shape(buf), rev(shape))
      expect_identical(as_array(buf), rev_axes(as_array(pjrt_buffer(x, dtype = dtype, shape = shape))))
    })
    x <- array(1:24, c(2L, 3L, 4L))
    expect_identical(as_array(pjrt_buffer(x, shape = rev(dim(x)), row_major = TRUE)), aperm(x))
  })

  it("requires `row_major` to be a flag", {
    expect_error(pjrt_buffer(c(1, 2), row_major = NA), "row_major")
    expect_error(pjrt_buffer(1:2, row_major = "yes"), "row_major")
    expect_error(pjrt_buffer(c(TRUE, FALSE), row_major = 1), "row_major")
    expect_error(pjrt_buffer(bit64::as.integer64(1:2), row_major = NULL), "row_major")
  })
})

describe("as_array(row_major = TRUE)", {
  it("returns the R array a reversed upload was made from", {
    for_reversal_cases(function(x, dtype, shape) {
      buf <- pjrt_buffer(x, dtype = dtype, shape = rev(shape), row_major = TRUE)
      expected <- as_array(pjrt_buffer(x, dtype = dtype, shape = shape))
      expect_identical(as_array(buf, row_major = TRUE), expected)
      expect_identical(as_array(buf, row_major = TRUE, await = FALSE), expected)
    })
  })

  it("returns a buffer with its axes reversed", {
    for_reversal_cases(function(x, dtype, shape) {
      buf <- pjrt_buffer(x, dtype = dtype, shape = shape)
      expected <- rev_axes(as_array(buf))
      expect_identical(as_array(buf, row_major = TRUE), expected)
      expect_identical(as_array(buf, row_major = TRUE, await = FALSE), expected)
    })
    x <- array(1:24, c(2L, 3L, 4L))
    expect_identical(as_array(pjrt_buffer(x), row_major = TRUE), aperm(x))
  })

  it("carries the reversed dim before the transfer is awaited", {
    x <- array(1:6, c(1L, 2L, 3L))
    result <- as_array(pjrt_buffer(x), await = FALSE, row_major = TRUE)
    expect_identical(dim(result), c(3L, 2L, 1L))
    expect_identical(result, aperm(x))
  })

  it("checks the values it returns", {
    buf <- suppressWarnings(pjrt_buffer(matrix(c(NA, 1:5), 2L, 3L), dtype = "i32"))
    expect_warning(as_array(buf, row_major = TRUE), "NA")
    expect_error(as_array(buf, check = "err", row_major = TRUE), "NA")
  })

  it("requires `row_major` to be a flag", {
    buf <- pjrt_buffer(c(1, 2))
    expect_error(as_array(buf, row_major = NA), "row_major")
    expect_error(as_array(buf, row_major = "yes", await = FALSE), "row_major")
  })
})

test_that("device works", {
  buf <- pjrt_buffer(1)
  expect_class(device(buf), "PJRTDevice")
  skip_if(is_cuda())
  expect_snapshot(as.character(device(buf)))
})

test_that("platform for PJRTBuffer", {
  buf_cpu <- pjrt_buffer(1, device = "cpu")
  expect_equal(platform(buf_cpu), "cpu")
  skip_if(!is_cuda())
  buf_cuda <- pjrt_buffer(1, device = "cuda")
  expect_equal(platform(buf_cuda), "cuda")
})

test_that("tests can compare buffers", {
  expect_equal(pjrt_buffer(1), pjrt_buffer(1))
  expect_failure(expect_equal(pjrt_buffer(1), pjrt_buffer(2)))
  expect_failure(expect_equal(pjrt_buffer(1), pjrt_scalar(1)))
})

test_that("No dim with pjrt_buffer", {
  skip_if(is_cuda())
  expect_equal(shape(pjrt_buffer(1)), 1L)
})

test_that("device print", {
  skip_if(is_cuda())
  expect_snapshot(print(device(pjrt_buffer(1))))
})

test_that("dim is integer", {
  expect_true(is.integer(shape(pjrt_buffer(1))))
})

test_that("can move back buffer without specifying client", {
  skip_if(!is_cuda())
  device_name <- "cuda"
  x <- pjrt_buffer(1, device = device_name)
  expect_equal(as_array(x), array(1))
  y <- pjrt_scalar(1, device = device_name)
  expect_equal(as_array(y), 1)
})

test_that("can create f32 and f64 buffers from integer data", {
  expect_equal(
    pjrt_buffer(c(1, 2, 3, 4), "f32"),
    pjrt_buffer(1:4, "f32")
  )

  expect_equal(
    pjrt_buffer(c(1, 2, 3, 4), "f64", shape = c(2, 2)),
    pjrt_buffer(1:4, "f64", shape = c(2, 2))
  )
})

test_that("can specify dims", {
  expect_equal(shape(pjrt_buffer(1:4, shape = c(2, 2))), c(2, 2))
})

test_that("prevent dubious recycling behavior", {
  expect_error(pjrt_buffer(1:2, shape = c(1, 4)), "but specified shape is")
  expect_error(pjrt_buffer(c(1, 2), shape = c(1, 4)), "but specified shape is")
  expect_error(pjrt_buffer(c(TRUE, FALSE), shape = c(1, 4)), "but specified shape is")

  # but 1 element works:
  expect_equal(
    pjrt_buffer(1, shape = c(1, 4)),
    pjrt_buffer(rep(1, 4), shape = c(1, 4))
  )
  expect_equal(
    pjrt_buffer(1L, shape = c(1, 4)),
    pjrt_buffer(rep(1L, 4), shape = c(1, 4))
  )
  expect_equal(
    pjrt_buffer(TRUE, shape = c(1, 4)),
    pjrt_buffer(rep(TRUE, 4), shape = c(1, 4))
  )

  x <- array(1:4, dim = c(1, 4))
  expect_error(pjrt_buffer(x, shape = c(1, 8)), "but specified shape is")
})

test_that("can compare dtypes", {
  expect_true(elt_type(pjrt_buffer(1, "f32")) == elt_type(pjrt_buffer(1, "f32")))
  expect_false(elt_type(pjrt_buffer(1, "f32")) == elt_type(pjrt_buffer(1, "f64")))
  # can compare to character
  expect_true(elt_type(pjrt_buffer(1, "f32")) == "f32")
  expect_true("f32" == elt_type(pjrt_buffer(1, "f32")))
  expect_false(elt_type(pjrt_buffer(1, "f32")) == "f64")
  expect_false("f64" == elt_type(pjrt_buffer(1, "f32")))
})

test_that("can change shape of array when creating buffer", {
  x <- array(1L, dim = 1L)
  expect_equal(shape(pjrt_buffer(x, shape = c(1, 1))), c(1, 1))
})

test_that("can create float from int", {
  expect_equal(
    pjrt_buffer(1:4, "f32"),
    pjrt_buffer(as.double(1:4), "f32")
  )
  expect_equal(
    pjrt_buffer(1:4, "f64"),
    pjrt_buffer(as.double(1:4), "f64")
  )
})

test_that("create 0-dim array from integer", {
  expect_equal(
    as_array(pjrt_buffer(integer(), "f32", shape = c(0, 1, 2))),
    array(integer(), dim = c(0, 1, 2))
  )
})

test_that("pjrt_empty allocates an uninitialized buffer of the requested shape", {
  e <- pjrt_empty("f32", c(1, 2, 3))
  expect_s3_class(e, "PJRTBuffer")
  expect_equal(shape(e), c(1, 2, 3))
  expect_true(elt_type(e) == "f32")
})

test_that("identity of buffer", {
  skip_if(is_cuda())
  x <- pjrt_buffer(1, device = "cpu")
  expect_equal(pjrt_buffer(x), x)
  expect_error(pjrt_buffer(x, dtype = "i32"), "Must use the same data type as the data")
  expect_error(pjrt_buffer(x, shape = c(1, 2)), "Must use the same shape as the data")
  skip_if(!is_cuda())
  expect_error(pjrt_buffer(x, device = as_pjrt_device("cuda")), "Must use the same device as the data")

  x <- pjrt_scalar(1, device = "cpu")
  expect_equal(pjrt_scalar(x), x)
  expect_error(pjrt_scalar(x, dtype = "i32"), "Must use the same data type as the data")
  skip_if(!is_cuda())
  expect_error(pjrt_scalar(x, device = as_pjrt_device("cuda")), "Must use the same device as the data")
})

test_that("recycle scalar to any length", {
  x <- pjrt_buffer(1, shape = c(1, 2))
  expect_equal(shape(x), c(1, 2))
})

test_that("can create dtype 'bool' from double", {
  expect_equal(pjrt_buffer(1, dtype = "bool"), pjrt_buffer(TRUE))
  expect_equal(pjrt_buffer(c(0, 1, 2), dtype = "bool"), pjrt_buffer(c(FALSE, TRUE, TRUE)))
  expect_equal(pjrt_buffer(c(0, 1, -2), dtype = "bool"), pjrt_buffer(c(FALSE, TRUE, TRUE)))
})

test_that("pjrt_buffer identity when working on a different client", {
  skip_if(!is_cuda())
  x <- pjrt_buffer(1, device = "cpu")
  device <- "cuda"
  expect_equal(x, pjrt_buffer(x, device = NULL))
  x <- pjrt_scalar(1, device = "cpu")
  expect_equal(x, pjrt_scalar(x, device = NULL))
})

test_that("Can create 'i32' from double", {
  expect_equal(pjrt_buffer(1:4, dtype = "f32"), pjrt_buffer(as.double(1:4), dtype = "f32"))
})

test_that("pred and i1 are aliases for bool", {
  for (alias in c("pred", "i1")) {
    expect_equal(pjrt_buffer(1, alias), pjrt_buffer(1, "bool"))
    expect_equal(pjrt_scalar(1, alias), pjrt_scalar(1, "bool"))
    expect_equal(pjrt_empty(shape = c(1, 0), alias), pjrt_empty(shape = c(1, 0), "bool"))
  }
})

test_that("pjrt_buffer accepts DataType objects", {
  # pjrt_buffer with DataType
  expect_equal(
    pjrt_buffer(c(1, 2, 3), dtype = xlamisc::as_dtype("f32")),
    pjrt_buffer(c(1, 2, 3), dtype = "f32")
  )
  expect_equal(
    pjrt_buffer(c(1, 2, 3), dtype = xlamisc::as_dtype("f64")),
    pjrt_buffer(c(1, 2, 3), dtype = "f64")
  )
  expect_equal(
    pjrt_buffer(1L, dtype = xlamisc::as_dtype("i32")),
    pjrt_buffer(1L, dtype = "i32")
  )
  expect_equal(
    pjrt_buffer(1L, dtype = xlamisc::as_dtype("ui8")),
    pjrt_buffer(1L, dtype = "ui8")
  )
  expect_equal(
    pjrt_buffer(TRUE, dtype = xlamisc::as_dtype("bool")),
    pjrt_buffer(TRUE, dtype = "bool")
  )

  # pjrt_scalar with DataType
  expect_equal(
    pjrt_scalar(42L, dtype = xlamisc::as_dtype("i32")),
    pjrt_scalar(42L, dtype = "i32")
  )
  expect_equal(
    pjrt_scalar(3.14, dtype = xlamisc::as_dtype("f64")),
    pjrt_scalar(3.14, dtype = "f64")
  )

  # pjrt_empty with DataType
  expect_equal(
    pjrt_empty(dtype = xlamisc::as_dtype("f32"), shape = c(0, 3)),
    pjrt_empty(dtype = "f32", shape = c(0, 3))
  )

  # raw buffer with DataType
  raw_data <- as.raw(rep(0, 24))
  expect_equal(
    pjrt_buffer(raw_data, dtype = xlamisc::as_dtype("f32"), shape = c(2, 3), row_major = FALSE),
    pjrt_buffer(raw_data, dtype = "f32", shape = c(2, 3), row_major = FALSE)
  )

  # raw scalar with DataType
  raw_scalar <- as.raw(rep(0, 4))
  expect_equal(
    pjrt_scalar(raw_scalar, dtype = xlamisc::as_dtype("f32")),
    pjrt_scalar(raw_scalar, dtype = "f32")
  )

  # identity preserves buffer when DataType matches
  buf <- pjrt_buffer(c(1, 2), dtype = "f32")
  expect_equal(pjrt_buffer(buf, dtype = xlamisc::as_dtype("f32")), buf)
  expect_error(pjrt_buffer(buf, dtype = xlamisc::as_dtype("i32")), "Must use the same data type")
})

test_that("raw buffer validates dtype and shape compatibility", {
  # f32 is 4 bytes per element, shape c(2, 3) = 6 elements = 24 bytes
  expect_error(
    pjrt_buffer(as.raw(1:10), dtype = "f32", shape = c(2, 3), row_major = FALSE),
    "Raw data has 10 bytes, but dtype.*f32.*with shape.*2, 3.*requires 24 bytes"
  )

  # too many bytes
  expect_error(
    pjrt_buffer(as.raw(1:8), dtype = "f32", shape = 1L, row_major = FALSE),
    "Raw data has 8 bytes, but dtype.*f32.*with shape.*1.*requires 4 bytes"
  )

  # correct size should work
  buf <- pjrt_buffer(as.raw(rep(0, 24)), dtype = "f32", shape = c(2, 3), row_major = FALSE)
  expect_equal(shape(buf), c(2, 3))

  # scalar from raw: f32 needs exactly 4 bytes
  expect_error(
    pjrt_scalar(as.raw(1:2), dtype = "f32"),
    "Raw data has 2 bytes, but dtype.*f32.*requires 4 bytes"
  )
})
describe("as_array(await = FALSE)", {
  it("returns the buffer's values as an R array", {
    original <- matrix(c(1.0, 2.0, 3.0, 4.0), nrow = 2L)
    result <- as_array(pjrt_buffer(original, dtype = "f32"), await = FALSE)
    expect_equal(result, original, tolerance = 1e-6)
  })

  it("matches as_array() across dtypes and shapes", {
    cases <- list(
      list(c(1.0, 2.0), "f64", 2L),
      list(1:6, "i32", c(2L, 3L)),
      list(1:6, "i8", c(3L, 2L)),
      list(c(TRUE, FALSE, TRUE), "bool", 3L),
      list(1:4, "i64", c(2L, 2L)),
      list(1:4, "ui32", 4L),
      list(3.5, "f32", integer()),
      list(numeric(), "f32", c(0L, 2L))
    )
    for (case in cases) {
      buf <- pjrt_buffer(case[[1L]], dtype = case[[2L]], shape = case[[3L]])
      expect_identical(as_array(buf, await = FALSE), as_array(buf))
    }
  })

  it("carries dim and class before the transfer is awaited", {
    result <- as_array(pjrt_buffer(1:6, dtype = "i64", shape = c(2L, 3L)), await = FALSE)
    expect_identical(dim(result), c(2L, 3L))
    expect_s3_class(result, "integer64")
    expect_identical(length(result), 6L)
  })

  it("is ready once awaited, and await() returns it invisibly", {
    result <- as_array(pjrt_buffer(c(1.0, 2.0), dtype = "f32"), await = FALSE)
    ready <- is_ready(result)
    expect_true(is.logical(ready))
    expect_length(ready, 1L)
    out <- withVisible(await(result))
    expect_false(out$visible)
    expect_identical(out$value, result)
    expect_true(is_ready(result))
  })

  it("can be modified like any R vector", {
    result <- as_array(pjrt_buffer(c(1.0, 2.0, 3.0), dtype = "f64"), await = FALSE)
    copy <- result
    copy[1L] <- 10
    expect_identical(as.vector(copy), c(10, 2, 3))
    expect_identical(as.vector(result), c(1, 2, 3))
  })

  it("serializes as a plain R array", {
    result <- as_array(pjrt_buffer(1:4, dtype = "i32", shape = c(2L, 2L)), await = FALSE)
    expect_identical(unserialize(serialize(result, NULL)), matrix(1:4, 2L, 2L))
  })

  it("keeps its source buffer alive until it is materialized", {
    buf <- pjrt_buffer(c(1.0, 2.0, 3.0), dtype = "f64")
    state <- new.env()
    state$collected <- FALSE
    reg.finalizer(buf, function(e) {
      state$collected <- TRUE
    })
    result <- as_array(buf, await = FALSE)
    rm(buf)
    gc()
    expect_false(state$collected)
    await(result)
    gc()
    expect_true(state$collected)
    expect_identical(as.vector(result), c(1, 2, 3))
  })

  it("checks its values when they are first read", {
    buf <- suppressWarnings(pjrt_buffer(NA_integer_, dtype = "i32"))
    result <- as_array(buf, await = FALSE)
    expect_warning(result[1L], "distinguish from")
    expect_no_warning(result[1L])
    expect_true(is.na(result))
    expect_no_warning(as.vector(as_array(buf, check = FALSE, await = FALSE)))
  })

  it("checks its values when awaited", {
    buf <- suppressWarnings(pjrt_buffer(NA_integer_, dtype = "i32"))
    result <- as_array(buf, await = FALSE)
    expect_warning(await(result), "distinguish from")
    expect_true(is_ready(result))
    expect_no_warning(result[1L])
  })

  it("rejects check = \"err\"", {
    buf <- pjrt_buffer(1, dtype = "f32")
    expect_error(as_array(buf, check = "err", await = FALSE), "requires `await = TRUE`")
    expect_no_error(as_array(buf, check = "warn", await = FALSE))
    expect_no_error(as_array(buf, check = FALSE, await = FALSE))
  })

  it("validates check before starting the transfer", {
    expect_error(as_array(pjrt_buffer(1, dtype = "f32"), check = TRUE, await = FALSE), "must be")
  })

  it("requires `await` to be a flag", {
    buf <- pjrt_buffer(1, dtype = "f32")
    expect_error(as_array(buf, await = NA), "await")
    expect_error(as_array(buf, await = "no"), "await")
  })

  it("can be collected before it is read", {
    # f32 is converted from a staging copy; f64 and i64 are written by PJRT into
    # the result vector itself, which must outlive the transfer regardless.
    for (dtype in c("f32", "f64", "i64")) {
      expect_no_error({
        for (i in 1:5) {
          as_array(pjrt_buffer(as.double(seq_len(1e5)), dtype = dtype), await = FALSE)
        }
        gc()
      })
    }
  })

  it("returns the dtypes R stores natively bit for bit, in column-major order", {
    m <- matrix(c(1.5, -2, 3e300, 4, 5, 6), 2L, 3L)
    k <- matrix(c(1L, -2L, .Machine$integer.max, 4L, 5L, 6L), 2L, 3L)
    expect_identical(as_array(pjrt_buffer(m, dtype = "f64")), m)
    expect_identical(as_array(pjrt_buffer(m, dtype = "f64"), await = FALSE)[,], m)
    expect_identical(as_array(pjrt_buffer(k, dtype = "i32")), k)
    expect_identical(as_array(pjrt_buffer(k, dtype = "i32"), await = FALSE)[,], k)
    i64 <- as_array(pjrt_buffer(k, dtype = "i64"))
    expect_identical(as.integer(i64), as.vector(k))
    expect_identical(dim(i64), dim(k))
    expect_identical(as.integer(as_array(pjrt_buffer(k, dtype = "i64"), await = FALSE)), as.vector(k))
    # ui64 above 2^63 arrives as the int64 with the same bits
    client <- pjrt_client("cpu")
    bytes <- as.raw(c(0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80))
    buf <- impl_client_buffer_from_raw(client, devices(client)[[1L]], bytes, 1L, "ui64")
    expect_identical(as.character(as_array(buf, check = FALSE)), "-9223372036854775807")
    expect_identical(as.character(as_array(buf, check = FALSE, await = FALSE)), "-9223372036854775807")
  })
})

describe("as_array() of a buffer without elements", {
  # The print fails on an attribute of the wrong type, so the execution that
  # produces the program's only output, which has no elements, fails.
  program <- pjrt_compile(pjrt_program(
    r"(
func.func @main(%x: tensor<0xf32>) -> tensor<0xf32> {
  stablehlo.custom_call @print_tensor(%x) {
    call_target_name = "print_tensor",
    backend_config = {reverse_dims = "yes"},
    has_side_effect = true,
    api_version = 4 : i32
  } : (tensor<0xf32>) -> ()
  "func.return"(%x) : (tensor<0xf32>) -> ()
}
)"
  ))

  it("raises the error of the execution that produced it", {
    expect_error(as_array(pjrt_execute(program, pjrt_empty("f32", 0L))), "reverse_dims")
  })

  it("raises it when awaited, with await = FALSE", {
    expect_error(await(as_array(pjrt_execute(program, pjrt_empty("f32", 0L)), await = FALSE)), "reverse_dims")
  })
})

test_that("pjrt_memory returns a PJRTMemory", {
  buf <- pjrt_buffer(1, dtype = "f32")
  mem <- pjrt_memory(buf)
  expect_class(mem, "PJRTMemory")
  expect_output(print(mem), "PJRTMemory")
})

test_that("await properly releases preserved objects", {
  # await() calls process_pending_releases(), which drains the deferred
  # release queue. Without this, memory would leak on backends with
  # async transfers (GPU/TPU).

  gc()
  gc()
  baseline <- gc()[2, 2] # Vcells used (MB)

  for (i in seq_len(50)) {
    # Zero-copy path: f64 from double, i32 from integer
    data_f64 <- as.double(seq_len(50000)) # ~400KB each
    buf_f64 <- pjrt_buffer(data_f64, dtype = "f64")
    await(buf_f64)
    rm(buf_f64, data_f64)

    data_i32 <- seq_len(50000) # ~200KB each
    buf_i32 <- pjrt_buffer(data_i32, dtype = "i32")
    await(buf_i32)
    rm(buf_i32, data_i32)

    # Copy path: f32 from double (requires type conversion)
    data_f32 <- as.double(seq_len(50000)) # ~200KB copy
    buf_f32 <- pjrt_buffer(data_f32, dtype = "f32")
    await(buf_f32)
    rm(buf_f32, data_f32)
  }

  # Force GC to reclaim any properly-released objects
  gc()
  gc()
  after <- gc()[2, 2]

  # Memory growth should be minimal
  memory_growth_mb <- after - baseline
  expect_lt(memory_growth_mb, 10)
})

describe("copy_buffer", {
  it("copies buffer to a different cpu device", {
    buf <- pjrt_buffer(c(1, 2, 3), device = "cpu:0")
    buf2 <- copy_buffer(buf, "cpu:1")

    expect_class(buf2, "PJRTBuffer")
    expect_equal(device(buf2), pjrt_device("cpu:1"))
    expect_equal(as_array(buf2), as_array(buf))
  })

  it("preserves dtype and shape", {
    buf <- pjrt_buffer(matrix(1:6, nrow = 2), dtype = "i32", device = "cpu:0")
    buf2 <- copy_buffer(buf, "cpu:1")

    expect_equal(shape(buf2), shape(buf))
    expect_equal(dtype(buf2), dtype(buf))
    expect_equal(as_array(buf2), as_array(buf))
  })

  it("leaves original buffer unchanged", {
    buf <- pjrt_buffer(c(1, 2, 3), device = "cpu:0")
    buf2 <- copy_buffer(buf, "cpu:1")

    expect_equal(device(buf), pjrt_device("cpu:0"))
    expect_equal(as_array(buf), array(c(1, 2, 3)))
  })

  it("returns identical buffer for same device", {
    buf <- pjrt_buffer(c(1, 2, 3), device = "cpu:0")
    buf2 <- copy_buffer(buf, "cpu:0")
    expect_identical(buf2, buf)
  })

  it("copies from cpu to cuda (cross-client)", {
    skip_if(!is_cuda())
    buf <- pjrt_buffer(matrix(c(1, 2, 3, 4), nrow = 2), dtype = "f32", device = "cpu:0")
    buf2 <- copy_buffer(buf, "cuda:0")

    expect_equal(device(buf2), pjrt_device("cuda:0"))
    expect_equal(as_array(buf2), as_array(buf))
    expect_equal(shape(buf2), shape(buf))
    expect_equal(dtype(buf2), dtype(buf))
  })

  it("copies from cuda to cpu (cross-client)", {
    skip_if(!is_cuda())
    buf <- pjrt_buffer(matrix(c(1, 2, 3, 4), nrow = 2), dtype = "f32", device = "cuda:0")
    buf2 <- copy_buffer(buf, "cpu:0")

    expect_equal(platform(device(buf2)), "cpu")
    expect_equal(as_array(buf2), as_array(buf))
    expect_equal(shape(buf2), shape(buf))
    expect_equal(dtype(buf2), dtype(buf))
  })
})

test_that("as_array respects a non-row-major executable output layout", {
  skip_if(!is_cpu())
  # Pin a column-major output layout via `mhlo.layout_mode = "{0,1}"` on the
  # function result (default is row-major, `{1,0}`). The device buffer is then
  # NOT row-major; readback must still return the correct logical matrix rather
  # than a transposed/garbled one.
  mlir <- '
module {
  func.func @main(%arg0: tensor<2x3xf32>) -> (tensor<2x3xf32> {mhlo.layout_mode = "{0,1}"}) {
    return %arg0 : tensor<2x3xf32>
  }
}
'
  prog <- pjrt_program(src = mlir, format = "mlir")
  exec <- pjrt_compile(prog, device = "cpu")
  m <- matrix(as.double(1:6), nrow = 2, ncol = 3)
  out <- pjrt_execute(exec, pjrt_buffer(m, dtype = "f32"))
  expect_equal(as_array(out), m, tolerance = 1e-6)
  # as_raw goes through the same device→host path, so it must agree too.
  expect_equal(as_raw(out, row_major = FALSE), as_raw(pjrt_buffer(m, dtype = "f32"), row_major = FALSE))
  expect_equal(as_raw(out, row_major = TRUE), as_raw(pjrt_buffer(m, dtype = "f32"), row_major = TRUE))
  expect_equal(await(as_array(out, await = FALSE)), m, tolerance = 1e-6)
  expect_identical(capture.output(print(out)), capture.output(print(pjrt_buffer(m, dtype = "f32"))))
})

describe("CPU buffer memory management", {
  vcells_mb <- function() {
    g <- gc(full = TRUE, verbose = FALSE)
    g["Vcells", "(Mb)"]
  }

  # The backing RAWSXP holds the payload plus up to 63 bytes of padding so the
  # data PJRT aliases can be 64-byte aligned (XLA's CPU client refuses the
  # zero-copy import below cpu::MinAlign()). The aliasing check proves the
  # buffer's device memory genuinely lives inside the RAWSXP -- i.e. the
  # zero-copy path was actually taken, not a silent copy into pool memory.
  expect_raw_backing <- function(buf, bytes) {
    p <- impl_test_buffer_keepalive(buf)
    expect_true(is.raw(p))
    expect_gte(length(p), bytes)
    expect_lt(length(p), bytes + 64L)
    expect_true(impl_test_buffer_aliases_keepalive(buf))
  }

  it("keeps pjrt_buffer's backing RAWSXP as the buffer's keepalive", {
    skip_if(!is_cpu())
    nfloats <- 1024L * 256L
    b <- pjrt_buffer(matrix(1.25, nfloats, 1), dtype = "f32")
    expect_raw_backing(b, nfloats * 4L)
  })

  it("keeps pjrt_empty's backing RAWSXP as the buffer's keepalive", {
    skip_if(!is_cpu())
    e <- pjrt_empty("f32", c(256L, 256L))
    expect_raw_backing(e, 256L * 256L * 4L)
  })

  # Every CPU buffer must be backed by a keepalive RAWSXP, including the
  # paths where R's in-memory layout already matches the dtype byte-for-byte
  # (so no per-element conversion happens) and the raw path. Otherwise that
  # buffer's host memory would be invisible to R's garbage collector.
  it("keeps the backing RAWSXP for a no-conversion f64 buffer", {
    skip_if(!is_cpu())
    n <- 4096L
    b <- pjrt_buffer(as.double(seq_len(n)), dtype = "f64")
    expect_raw_backing(b, n * 8L)
  })

  it("keeps the backing RAWSXP for a no-conversion i32 buffer", {
    skip_if(!is_cpu())
    n <- 4096L
    b <- pjrt_buffer(seq_len(n), dtype = "i32")
    expect_raw_backing(b, n * 4L)
  })

  it("keeps the backing RAWSXP for an integer64 buffer", {
    skip_if(!is_cpu())
    n <- 4096L
    b <- pjrt_buffer(bit64::as.integer64(seq_len(n)), dtype = "i64")
    expect_raw_backing(b, n * 8L)
  })

  it("keeps the backing RAWSXP for a raw buffer", {
    skip_if(!is_cpu())
    b <- pjrt_buffer(raw(4096L * 4L), dtype = "f32", shape = 4096L, row_major = FALSE)
    expect_raw_backing(b, 4096L * 4L)
  })

  # A row-major upload is in the device's default layout, which XLA's CPU
  # client imports zero-copy at any rank (column-major strides it copies).
  it("aliases a row-major upload of any rank in its backing RAWSXP", {
    skip_if(!is_cpu())
    shape <- c(16L, 32L, 64L)
    expect_raw_backing(
      pjrt_buffer(array(1.25, shape), dtype = "f32", shape = rev(shape), row_major = TRUE),
      32768L * 4L
    )
    expect_raw_backing(
      pjrt_buffer(array(1.25, shape), dtype = "f64", shape = rev(shape), row_major = TRUE),
      32768L * 8L
    )
    expect_raw_backing(pjrt_buffer(array(1L, shape), dtype = "i32", shape = rev(shape), row_major = TRUE), 32768L * 4L)
  })

  it("reports the backing RAWSXP size via object.size, not just the pointer", {
    skip_if(!is_cpu())
    nfloats <- 1024L * 256L
    expected_bytes <- nfloats * 4L
    b <- pjrt_buffer(matrix(1.25, nfloats, 1), dtype = "f32")
    size <- as.numeric(object.size(b))
    # The RAWSXP backing the buffer is its keepalive, so
    # object.size traverses it and reports (at least) the data's bytes,
    # rather than the handful of bytes an external pointer alone occupies.
    expect_gte(size, expected_bytes)
    # And it's the data dominating the size, not some unrelated allocation.
    expect_lt(size - expected_bytes, 1024L)
  })

  it("keeps RAWSXPs alive under GC pressure while the XPtr is reachable", {
    skip_if(!is_cpu())
    bufs <- lapply(1:8, function(i) {
      pjrt_buffer(matrix(0.5, 1024L * 1024L, 1), dtype = "f32")
    })
    for (i in 1:5) {
      invisible(rnorm(1e5))
      gc(full = TRUE)
    }
    expect_true(all(as.numeric(as_array(bufs[[1]])) == 0.5))
  })

  it("reclaims RAWSXPs when XPtrs go out of scope", {
    skip_if(!is_cpu())
    gc(full = TRUE)
    gc(full = TRUE)
    before <- vcells_mb()

    bufs <- lapply(1:20, function(i) {
      pjrt_buffer(matrix(0.5, 1024L * 1024L, 1), dtype = "f32")
    })
    during <- vcells_mb()
    # 20 buffers x 4 MB f32 = ~80 MB. Allow some slack for accounting noise.
    expect_gt(during - before, 70)

    rm(bufs)
    gc(full = TRUE)
    gc(full = TRUE)
    after <- vcells_mb()
    expect_lt(abs(after - before), 5)
  })
})

describe("PJRTBuffer serialization", {
  roundtrip <- function(x) unserialize(serialize(x, NULL))

  it("round-trips the data, dtype and shape", {
    bufs <- list(
      pjrt_buffer(matrix(c(1.5, 2.5, 3.5, 4.5, 5.5, 6.5), 2L), dtype = "f32"),
      pjrt_buffer(array(1:24, 2:4), dtype = "i64"),
      pjrt_buffer(c(TRUE, FALSE, TRUE)),
      pjrt_buffer(matrix(c(1.5, -2, 3, 0.25), 2L), dtype = "bf16"),
      pjrt_buffer(matrix(c(0.5, -2.5, 65504, 2^-24), 2L), dtype = "f16"),
      pjrt_scalar(3L, dtype = "ui8"),
      pjrt_empty(dtype = "f64", shape = c(0L, 3L))
    )
    for (buf in bufs) {
      buf2 <- roundtrip(buf)
      expect_class(buf2, "PJRTBuffer")
      expect_identical(dtype(buf2), dtype(buf))
      expect_identical(shape(buf2), shape(buf))
      expect_identical(as_array(buf2), as_array(buf))
    }
  })

  it("restores the buffer on the default device", {
    skip_if(!is_cpu())
    buf <- pjrt_buffer(c(1, 2, 3), device = "cpu:1")
    buf2 <- roundtrip(buf)
    expect_identical(device(buf2), as_pjrt_device(NULL))
    expect_identical(as_array(buf2), as_array(buf))
  })

  it("restores the buffer on the device the unserialize hook names", {
    skip_if(!is_cpu())
    buf <- pjrt_buffer(c(1, 2, 3))
    old <- the[["unserialize_device"]]
    withr::defer(assign("unserialize_device", old, envir = the))
    the[["unserialize_device"]] <- "cpu:1"
    expect_identical(device(roundtrip(buf)), pjrt_device("cpu:1"))
    the[["unserialize_device"]] <- function() pjrt_device("cpu:1")
    expect_identical(device(roundtrip(buf)), pjrt_device("cpu:1"))
  })

  it("round-trips buffers nested in other objects through saveRDS()", {
    path <- withr::local_tempfile(fileext = ".rds")
    x <- list(a = pjrt_buffer(1:3), b = list(pjrt_buffer(c(1, 2))))
    saveRDS(x, path)
    y <- readRDS(path)
    expect_identical(as_array(y$a), as_array(x$a))
    expect_identical(as_array(y$b[[1L]]), as_array(x$b[[1L]]))
  })

  it("loads pjrt when read in a fresh session", {
    skip_on_cran()
    skip_if_not_installed("callr")
    path <- withr::local_tempfile(fileext = ".rds")
    saveRDS(pjrt_buffer(c(1, 2, 3)), path)
    res <- callr::r(function(path) pjrt::as_array(readRDS(path)), list(path = path))
    expect_identical(res, array(c(1, 2, 3)))
  })

  it("writes a buffer referenced several times once", {
    buf <- pjrt_buffer(as.double(seq_len(10000L)))
    other <- pjrt_buffer(as.double(seq_len(10000L)))
    env <- new.env(parent = emptyenv())
    env$buf <- buf
    once <- serialize(list(buf), NULL)
    twice <- serialize(list(buf, other), NULL)
    shared <- serialize(list(buf, list(buf), env, structure(1L, buf = buf)), NULL)
    expect_gt(length(twice) - length(once), 40000L)
    expect_lt(length(shared) - length(once), 1000L)

    x <- unserialize(shared)
    expect_identical(as_array(x[[2L]][[1L]]), as_array(buf))
    expect_identical(as_array(attr(x[[4L]], "buf")), as_array(buf))
  })

  it("serializes deterministically and leaves the buffer unchanged", {
    buf <- pjrt_buffer(c(1, 2, 3))
    attrs <- attributes(buf)
    expect_identical(serialize(buf, NULL), serialize(buf, NULL))
    expect_identical(attributes(buf), attrs)
    expect_equal(roundtrip(buf), buf)
  })

  it("loads a buffer donated before serialization without data", {
    skip_if(!is_cpu())
    mlir <- '
module @double_inplace {
  func.func @main(%arg0: tensor<2xf32> {tf.aliasing_output = 0 : i32}) -> tensor<2xf32> {
    %out = stablehlo.add %arg0, %arg0 : tensor<2xf32>
    return %out : tensor<2xf32>
  }
}
'
    exec <- pjrt_compile(pjrt_program(src = mlir, format = "mlir"), device = "cpu")
    x <- pjrt_buffer(c(1, 2), dtype = "f32")
    pjrt_execute(exec, x)
    expect_error(as_array(roundtrip(x)), "holds no data")
  })
})

describe("pjrt_buffer_delete()", {
  deleted <- "called on deleted or donated buffer"
  double_mlir <- r"(
func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
  %out = stablehlo.add %x, %x : tensor<2xf32>
  return %out : tensor<2xf32>
}
)"

  it("refuses every later use, metadata read before it included", {
    exec <- pjrt_compile(pjrt_program(src = double_mlir, format = "mlir"))
    x <- pjrt_buffer(c(1, 2), dtype = "f32")
    expect_equal(as_array(pjrt_execute(exec, x)), array(c(2, 4), 2L))
    expect_identical(shape(x), 2L)
    pjrt_buffer_delete(x)
    expect_error(as_array(x), deleted)
    expect_error(shape(x), deleted)
    expect_error(pjrt_execute(exec, x), deleted)
  })

  it("does nothing on a deleted or donated buffer", {
    buf <- pjrt_buffer(c(1, 2, 3))
    pjrt_buffer_delete(buf)
    expect_null(pjrt_buffer_delete(buf))
    skip_if(!is_cpu())
    aliasing_mlir <- r"(
func.func @main(%x: tensor<2xf32> {tf.aliasing_output = 0 : i32}) -> tensor<2xf32> {
  %out = stablehlo.add %x, %x : tensor<2xf32>
  return %out : tensor<2xf32>
}
)"
    exec <- pjrt_compile(pjrt_program(src = aliasing_mlir, format = "mlir"), device = "cpu")
    x <- pjrt_buffer(c(1, 2), dtype = "f32")
    out <- pjrt_execute(exec, x)
    expect_null(pjrt_buffer_delete(x))
    expect_equal(as_array(out), array(c(2, 4), 2L))
  })

  it("leaves a running execution correct", {
    n <- 1000L
    mlir <- gsub(
      "TYPE",
      sprintf("tensor<%1$dx%1$dxf32>", n),
      "func.func @main(%x: TYPE) -> TYPE {
         %out = stablehlo.dot_general %x, %x, contracting_dims = [1] x [0] : (TYPE, TYPE) -> TYPE
         return %out : TYPE
       }"
    )
    exec <- pjrt_compile(pjrt_program(src = mlir, format = "mlir"))
    data <- matrix(stats::runif(n^2), n, n)
    want <- as_array(pjrt_execute(exec, pjrt_buffer(data, dtype = "f32")))
    x <- pjrt_buffer(data, dtype = "f32")
    out <- pjrt_execute(exec, x)
    pjrt_buffer_delete(x)
    # XLA's CPU dot need not repeat bit for bit across runs; a read of freed
    # memory would be far off, not a rounding step away
    expect_equal(as_array(out), want, tolerance = 1e-5)
  })

  it("leaves the buffer to the finalizer", {
    buf <- pjrt_buffer(c(1, 2, 3))
    pjrt_buffer_delete(buf)
    rm(buf)
    gc()
    expect_equal(as_array(pjrt_buffer(c(1, 2))), array(c(1, 2), 2L))
  })

  it("makes serializing the buffer an error", {
    buf <- pjrt_buffer(c(1, 2, 3))
    pjrt_buffer_delete(buf)
    expect_error(serialize(buf, NULL), deleted)
  })

  it("deletes a buffer that was unserialized and not yet used", {
    buf <- unserialize(serialize(pjrt_buffer(c(1, 2, 3)), NULL))
    pjrt_buffer_delete(buf)
    expect_error(as_array(buf), deleted)
  })
})

describe("pjrt_buffer_adopt()", {
  # 3 x 2 f32 in row-major order.
  bytes <- writeBin(c(1, 2, 3, 4, 5, 6), raw(), size = 4L)
  matrix_3x2 <- matrix(c(1, 3, 5, 2, 4, 6), 3L, 2L)
  release <- impl_test_adopted_release()
  adopt <- function(mem = impl_test_adopted_alloc(bytes), size = length(bytes), shape = c(3L, 2L)) {
    pjrt_buffer_adopt(mem, size, release, "f32", shape)
  }
  # A release can run on an XLA thread, so a block can go just after a delete.
  expect_released <- function(live) {
    deadline <- Sys.time() + 10
    while (impl_test_adopted_live() > live && Sys.time() < deadline) {
      Sys.sleep(0.001)
    }
    expect_identical(impl_test_adopted_live(), live)
  }

  it("holds the memory's values and gives it back on delete", {
    live <- impl_test_adopted_live()
    buf <- adopt()
    expect_equal(as_array(buf), matrix_3x2)
    pjrt_buffer_delete(buf)
    expect_released(live)
    # a scalar and an empty shape
    for (data in list(bytes[1:4], raw(0))) {
      buf <- adopt(impl_test_adopted_alloc(data), length(data), if (length(data)) integer() else 0L)
      expect_identical(as_raw(buf, row_major = TRUE), data)
      pjrt_buffer_delete(buf)
    }
    expect_released(live)
  })

  it("is an input to an execution", {
    mlir <- r"(
func.func @main(%x: tensor<3x2xf32>) -> tensor<3x2xf32> {
  %out = stablehlo.add %x, %x : tensor<3x2xf32>
  return %out : tensor<3x2xf32>
}
)"
    exec <- pjrt_compile(pjrt_program(src = mlir, format = "mlir"))
    live <- impl_test_adopted_live()
    buf <- adopt()
    expect_equal(as_array(pjrt_execute(exec, buf)), 2 * matrix_3x2)
    pjrt_buffer_delete(buf)
    expect_released(live)
  })

  it("is consumed by a program that declares an alias on it, whose output outlives it", {
    mlir <- r"(
func.func @main(%x: tensor<3x2xf32> {tf.aliasing_output = 0 : i32}) -> tensor<3x2xf32> {
  %out = stablehlo.add %x, %x : tensor<3x2xf32>
  return %out : tensor<3x2xf32>
}
)"
    exec <- pjrt_compile(pjrt_program(src = mlir, format = "mlir"))
    live <- impl_test_adopted_live()
    out <- pjrt_execute(exec, adopt())
    expect_released(live)
    expect_equal(as_array(out), 2 * matrix_3x2)
  })

  it("releases the memory once, on delete or through the finalizer", {
    live <- impl_test_adopted_live()
    buf <- adopt()
    pjrt_buffer_delete(buf)
    pjrt_buffer_delete(buf)
    expect_released(live)
    local(adopt())
    rm(buf)
    gc()
    expect_released(live)
  })

  it("outlives a running execution that reads it", {
    n <- 1000L
    mlir <- gsub(
      "TYPE",
      sprintf("tensor<%1$dx%1$dxf32>", n),
      "func.func @main(%x: TYPE) -> TYPE {
         %out = stablehlo.dot_general %x, %x, contracting_dims = [1] x [0] : (TYPE, TYPE) -> TYPE
         return %out : TYPE
       }"
    )
    exec <- pjrt_compile(pjrt_program(src = mlir, format = "mlir"))
    data <- stats::runif(n^2)
    want <- as_array(pjrt_execute(exec, pjrt_buffer(matrix(data, n, n, byrow = TRUE), dtype = "f32")))
    live <- impl_test_adopted_live()
    run <- function() {
      buf <- adopt(impl_test_adopted_alloc(writeBin(data, raw(), size = 4L)), 4 * n^2, c(n, n))
      list(buf = buf, out = pjrt_execute(exec, buf))
    }
    # XLA's CPU dot need not repeat bit for bit across runs; a read of freed
    # memory would be far off, not a rounding step away
    deleted <- run()
    pjrt_buffer_delete(deleted$buf)
    expect_equal(as_array(deleted$out), want, tolerance = 1e-5)
    dropped <- run()$out
    gc()
    expect_equal(as_array(dropped), want, tolerance = 1e-5)
    expect_released(live)
  })

  it("leaves the memory with `mem` when it refuses", {
    live <- impl_test_adopted_live()
    mem <- impl_test_adopted_alloc(bytes)
    expect_error(adopt(mem, shape = c(2L, 2L)), "holds 24 bytes but the shape needs 16")
    buf <- adopt(mem)
    expect_equal(as_array(buf), matrix_3x2)
    # adopted, `mem` holds nothing
    expect_error(adopt(mem), "null pointer")
    pjrt_buffer_delete(buf)
    expect_released(live)
  })

  it("copies to another device, giving the memory back once copied", {
    skip_if(is_cpu())
    live <- impl_test_adopted_live()
    buf <- pjrt_buffer_adopt(impl_test_adopted_alloc(bytes), length(bytes), release, "f32", c(3L, 2L))
    expect_released(live)
    expect_equal(as_array(buf), matrix_3x2)
  })
})

describe("PJRTBuffer", {
  it("is identical only to itself", {
    buf <- pjrt_buffer(c(1, 2, 3))
    expect_true(identical(buf, buf))
    expect_false(identical(buf, pjrt_buffer(c(1, 2, 3))))
  })

  it("stays whole when combined with c()", {
    buf <- pjrt_buffer(c(1, 2, 3))
    x <- c(list(buf), buf)
    expect_length(x, 2L)
    expect_identical(x[[2L]], buf)
  })
})
