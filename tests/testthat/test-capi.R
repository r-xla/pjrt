# The C interface in inst/include/pjrt/api.h, called through the stubs another
# package uses (src/test-capi.cpp).

test_that("the C interface registers the version its header declares", {
  versions <- impl_capi_versions()
  expect_identical(versions$registered, versions$header)
})

test_that("C entry points return a sentinel and a message on a wrong argument", {
  client <- pjrt_client()
  res <- impl_capi_errors(client, pjrt_buffer(1))
  expect_true(res$client_api)
  expect_identical(res$client_api_message, "expected a PJRTClient")
  expect_true(res$client)
  expect_identical(res$client_message, "expected a PJRTClient")
  expect_true(res$device)
  expect_identical(res$device_message, "expected a PJRTDevice")
  expect_true(res$wrap_client)
  expect_identical(res$wrap_client_message, "expected a PJRTClient")
  expect_true(res$wrap_buffer)
  expect_identical(res$wrap_buffer_message, "`buffer` must not be NULL")
  expect_true(res$ok)
  expect_true(res$cleared)
})

test_that("a buffer made through the C interface is a pjrt buffer", {
  client <- pjrt_client()
  device <- devices(client)[[1L]]
  x <- c(1.5, -2, 3.25, 4, 0, 6)
  buf <- impl_capi_buffer_f32(client, device, x, c(6L))
  expect_s3_class(buf, "PJRTBuffer")
  expect_equal(dtype(buf), xlamisc::as_dtype("f32"))
  expect_identical(shape(buf), 6L)
  expect_equal(device(buf), device)
  expect_identical(as_array(buf), array(x, 6L))

  src <- r"(
func.func @main(%x: tensor<6xf32>) -> tensor<6xf32> {
  %0 = stablehlo.add %x, %x : tensor<6xf32>
  return %0 : tensor<6xf32>
}
)"
  exe <- pjrt_compile(pjrt_program(src), device = device)
  expect_identical(as_array(pjrt_execute(exe, buf)), array(2 * x, 6L))

  rm(buf)
  gc()
  succeed()
})
