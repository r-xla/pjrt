#' @title Create a PJRT Device
#' @description
#' Create a PJRT Device from an R object.
#' @section Extractors:
#' * [`platform()`] for a `character(1)` representation of the platform.
#' * [`device_attributes()`] for the attributes the plugin reports for it.
#' @param device (any)\cr
#'   The device.
#' @return `PJRTDevice`
#' @examplesIf plugins_downloaded("cpu")
#' # Show available devices for CPU client
#' devices(pjrt_client("cpu"))
#' # Create device 0 for CPU client
#' dev <- pjrt_device("cpu:0")
#' dev
#' @export
pjrt_device <- function(device) {
  if (inherits(device, "PJRTDevice")) {
    return(device)
  }
  if (is.character(device) && length(device) == 1 && nchar(device) > 0) {
    return(as_pjrt_device(device))
  }
  cli_abort("Must be a PJRTDevice or a platform name")
}

#' @title Get Device Attributes
#' @description
#' Get the attributes the plugin reports for a device. A CUDA device reports,
#' among others, its `compute_capability` (e.g. `"8.6"`), `core_count` and
#' `device_memory_bytes_limit`. The set of attributes depends on the plugin.
#' @param device (`PJRTDevice` | `character(1)`)\cr
#'   The device, or a device specification such as `"cuda:0"`.
#' @return (named `list()`)\cr
#'   One element per attribute, named after it. A string attribute is a
#'   `character(1)`, a boolean a `logical(1)`, a float a `double(1)`, and an
#'   integer or a list of integers an `integer` vector where the values fit and
#'   a `double` vector otherwise. An attribute of a type pjrt does not know is `NA`.
#' @examplesIf plugins_downloaded("cpu")
#' device_attributes("cpu")
#' @export
device_attributes <- function(device) {
  impl_device_attributes(pjrt_device(device))
}


#' @include client.R
#' @export
platform.PJRTDevice <- function(x, ...) {
  platform_from_device_string(as.character(x))
}

# Extract the platform name (e.g. "cuda", "cpu") from a PJRT device's
# `to_string` representation (e.g. "CudaDevice(id=0)", "CpuDevice(id=0)"):
# strip the leading [A-Za-z]+ run, drop a trailing "Device", and lowercase.
# Used for both PJRTDevice and PJRTBuffer so they agree with platform.PJRTClient.
# Memoized: the device-string domain is tiny and this is on the hot dispatch
# path, so we avoid the regex after the first occurrence of each string.
platform_from_device_string <- function(desc) {
  cached <- the[["platforms"]][[desc]]
  if (!is.null(cached)) {
    return(cached)
  }
  letters_only <- regmatches(desc, regexpr("^[A-Za-z]+", desc, perl = TRUE))
  plat <- tolower(sub("Device$", "", letters_only))
  the[["platforms"]][[desc]] <- plat
  plat
}
