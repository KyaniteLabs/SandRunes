#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns NULL unless an explicitly configured runtime is available.
GGML_BACKEND_API ggml_backend_t     ggml_backend_ane_init(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_ane_reg(void);

#ifdef __cplusplus
}
#endif
