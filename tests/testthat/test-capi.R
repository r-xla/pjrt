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

test_that("a buffer made through the C interface is a pjrt buffer on every device", {
  client <- pjrt_client()
  x <- c(1.5, -2, 3.25, 4, 0, 6)
  src <- r"(
func.func @main(%x: tensor<6xf32>) -> tensor<6xf32> {
  %0 = stablehlo.add %x, %x : tensor<6xf32>
  return %0 : tensor<6xf32>
}
)"
  for (device in devices(client)) {
    buf <- impl_capi_buffer_f32(client, device, x, 6L)
    expect_s3_class(buf, "PJRTBuffer")
    expect_equal(dtype(buf), xlamisc::as_dtype("f32"))
    expect_identical(shape(buf), 6L)
    expect_equal(device(buf), device)
    expect_identical(as_array(buf), array(x, 6L))

    exe <- pjrt_compile(pjrt_program(src), device = device)
    expect_identical(as_array(pjrt_execute(exe, buf)), array(2 * x, 6L))
  }

  rm(buf)
  gc()
  succeed()
})

test_that("a buffer made through the C interface copies to other devices", {
  client <- pjrt_client()
  devs <- devices(client)
  targets <- c(devs[-1L], if (is_cuda()) list(pjrt_device("cpu:0")))
  skip_if(length(targets) == 0L, "no other device")
  x <- c(1.5, -2, 3.25, 4, 0, 6)
  buf <- impl_capi_buffer_f32(client, devs[[1L]], x, 6L)
  for (target in targets) {
    moved <- copy_buffer(buf, target)
    expect_equal(device(moved), target)
    expect_identical(as_array(moved), array(x, 6L))
  }
})
