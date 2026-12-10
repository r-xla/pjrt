# The C interface in inst/include/pjrt/api.h, called through the stubs another
# package uses (src/capi_test.cpp).

lend <- function(client, device, x, wrap_client = client) {
  alias <- tolower(platform(client)) == "cpu"
  impl_test_capi_lend_f32(client, device, x, alias, wrap_client)
}

# Lent memory comes back through PJRT's events, which may fire on its threads.
expect_lent <- function(n) {
  for (i in 1:1000) {
    if (impl_test_capi_live_blocks() == n) {
      break
    }
    Sys.sleep(0.01)
  }
  expect_identical(impl_test_capi_live_blocks(), n)
}

test_that("pjrt_c_api_init() accepts the installed pjrt", {
  expect_null(impl_test_capi_init())
})

test_that("each entry point refuses an object it does not take", {
  client <- pjrt_client()
  refused <- c(
    client_api = TRUE,
    client = TRUE,
    device = TRUE,
    null_buffer = TRUE,
    accepts_client = TRUE
  )
  others <- list(
    NULL,
    pjrt_buffer(1),
    structure(list(), class = c("PJRTClient", "PJRTDevice")),
    # serialization leaves an object's address NULL
    unserialize(serialize(client, NULL)),
    unserialize(serialize(devices(client)[[1L]], NULL))
  )
  for (other in others) {
    expect_identical(impl_test_capi_refuses(client, other), refused)
  }
})

test_that("a buffer made through the C interface is a pjrt buffer on every device", {
  client <- pjrt_client()
  x <- c(1.5, -2, 3.25, 4, 0, 6)
  for (device in devices(client)) {
    buf <- lend(client, device, x)
    expect_s3_class(buf, "PJRTBuffer")
    expect_equal(dtype(buf), xlamisc::as_dtype("f32"))
    expect_identical(shape(buf), 6L)
    expect_equal(device(buf), device)
    expect_identical(as_array(buf), array(x, 6L))
  }
})

test_that("pjrt destroys a wrapped buffer, which gives lent memory back", {
  client <- pjrt_client("cpu")
  gc()
  expect_lent(0L)
  buf <- lend(client, devices(client)[[1L]], c(1, 2, 3))
  # on a CPU the buffer is the lent memory, so PJRT holds it until pjrt
  # destroys the buffer
  expect_lent(1L)
  rm(buf)
  gc()
  expect_lent(0L)
})

test_that("a refused wrap leaves the buffer with its caller", {
  client <- pjrt_client("cpu")
  gc()
  expect_lent(0L)
  unwrapped <- lend(client, devices(client)[[1L]], 1, wrap_client = pjrt_buffer(1))
  expect_false(inherits(unwrapped, "PJRTBuffer"))
  # pjrt did not take it: the buffer, and so its lent memory, outlives a
  # collection until its caller destroys it
  gc()
  expect_lent(1L)
  impl_test_capi_destroy(client, unwrapped)
  expect_lent(0L)
})
