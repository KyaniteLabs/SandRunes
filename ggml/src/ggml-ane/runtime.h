#pragma once

#include "ggml.h"

#include <memory>

struct ane_runtime {
    virtual ~ane_runtime() = default;
    virtual bool supports(const ggml_tensor & op) const = 0;
    virtual ggml_status compute(ggml_tensor & op) = 0;
};

bool ane_has_host_data(const ggml_tensor & t);

std::unique_ptr<ane_runtime> ane_make_runtime();
std::unique_ptr<ane_runtime> ane_make_mock();
