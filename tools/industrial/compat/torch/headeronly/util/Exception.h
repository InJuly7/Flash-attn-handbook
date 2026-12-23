#pragma once
// Build adapter for H20's PyTorch 2.8; only the upstream host-side input check
// in hopper/static_switch.h includes this newer header. No device code is changed.
#include <c10/util/Exception.h>
#define STD_TORCH_CHECK TORCH_CHECK
