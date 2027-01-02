#ifndef SANDRUNE_MOBILE_GPU_SELECT_H
#define SANDRUNE_MOBILE_GPU_SELECT_H

/*
 * Mobile single-GPU routing policy shared across SandRunes mobile bridges.
 * Pure C++17 header: zero OS-specific headers, zero llama/ggml includes, zero
 * process environment mutations.
 *
 * Why: on one SoC the Vulkan and OpenCL ggml backends can each expose the SAME
 * physical GPU as a separate device. llama.cpp's default device selection would
 * layer-split (LLAMA_SPLIT_MODE_LAYER) the model across both views of that GPU.
 * This policy selects AT MOST ONE GPU device so callers bind exactly one entry
 * into the NULL-terminated llama_model_params.devices array, or clamp to CPU.
 *
 *   Adreno / Qualcomm                          -> OpenCL, else Vulkan, else CPU
 *   PowerVR / Imagination / Mali / Immortalis /
 *   Xclipse / any other GPU                    -> Vulkan, else OpenCL, else CPU
 *   explicit override                          -> requested backend when present,
 *                                                 otherwise the automatic policy
 */

#include <cctype>
#include <cstring>
#include <string>
#include <vector>

enum sandrune_mobile_gpu_backend_kind {
    SANDRUNE_MOBILE_GPU_BACKEND_NONE   = 0, /* CPU only: n_gpu_layers must be 0. */
    SANDRUNE_MOBILE_GPU_BACKEND_VULKAN = 1,
    SANDRUNE_MOBILE_GPU_BACKEND_OPENCL = 2
};

enum sandrune_mobile_gpu_override_kind {
    SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO   = 0,
    SANDRUNE_MOBILE_GPU_OVERRIDE_VULKAN = 1,
    SANDRUNE_MOBILE_GPU_OVERRIDE_OPENCL = 2,
    SANDRUNE_MOBILE_GPU_OVERRIDE_CPU    = 3
};

struct sandrune_mobile_gpu_candidate_t {
    std::string vendor_renderer; /* Vendor/renderer text, e.g. "Adreno (TM) 740"; may be empty. */
    sandrune_mobile_gpu_backend_kind backend = SANDRUNE_MOBILE_GPU_BACKEND_NONE;
    void * device = nullptr;     /* Opaque backend device handle (ggml_backend_dev_t on Android); null = not bindable. */
    int index = -1;              /* Enumeration index of the device, -1 when unknown. */
};

struct sandrune_mobile_gpu_selection_t {
    sandrune_mobile_gpu_backend_kind backend = SANDRUNE_MOBILE_GPU_BACKEND_NONE;
    void * device = nullptr;     /* The single selected device; always null when backend is *_NONE. */
    int index = -1;
    std::string vendor_renderer; /* Description of the selected device; empty for CPU. */
    const char * reason = "no gpu backend available";
};

inline char sandrune_mobile_gpu_lower(char c) {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
}

/* Case-insensitive substring test; a null or empty needle never matches. */
inline bool sandrune_mobile_gpu_text_contains(const std::string & text, const char * needle) {
    if (!needle || needle[0] == '\0') {
        return false;
    }
    const size_t nlen = std::strlen(needle);
    if (text.size() < nlen) {
        return false;
    }
    for (size_t i = 0; i + nlen <= text.size(); ++i) {
        size_t j = 0;
        while (j < nlen && sandrune_mobile_gpu_lower(text[i + j]) == sandrune_mobile_gpu_lower(needle[j])) {
            ++j;
        }
        if (j == nlen) {
            return true;
        }
    }
    return false;
}

/* Case-insensitive whole-string test; a null or empty other never matches. */
inline bool sandrune_mobile_gpu_text_equals(const std::string & text, const char * other) {
    if (!other || other[0] == '\0') {
        return false;
    }
    const size_t olen = std::strlen(other);
    if (text.size() != olen) {
        return false;
    }
    for (size_t i = 0; i < olen; ++i) {
        if (sandrune_mobile_gpu_lower(text[i]) != sandrune_mobile_gpu_lower(other[i])) {
            return false;
        }
    }
    return true;
}

inline bool sandrune_mobile_gpu_is_adreno(const std::string & vendor_renderer) {
    return sandrune_mobile_gpu_text_contains(vendor_renderer, "adreno") ||
           sandrune_mobile_gpu_text_contains(vendor_renderer, "qualcomm");
}

inline const char * sandrune_mobile_gpu_backend_label(const sandrune_mobile_gpu_backend_kind kind) {
    switch (kind) {
        case SANDRUNE_MOBILE_GPU_BACKEND_VULKAN:
            return "Vulkan";
        case SANDRUNE_MOBILE_GPU_BACKEND_OPENCL:
            return "OpenCL";
        case SANDRUNE_MOBILE_GPU_BACKEND_NONE:
        default:
            return "cpu";
    }
}

/* Parses "vulkan" / "opencl" / "cpu" / "none" case-insensitively (surrounding blanks ignored).
 * Null, empty, or unrecognized input maps to SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO. */
inline sandrune_mobile_gpu_override_kind sandrune_mobile_gpu_parse_override(const char * text) {
    if (!text) {
        return SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO;
    }
    std::string value(text);
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
        value.erase(value.begin());
    }
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
        value.pop_back();
    }
    if (sandrune_mobile_gpu_text_equals(value, "vulkan")) {
        return SANDRUNE_MOBILE_GPU_OVERRIDE_VULKAN;
    }
    if (sandrune_mobile_gpu_text_equals(value, "opencl")) {
        return SANDRUNE_MOBILE_GPU_OVERRIDE_OPENCL;
    }
    if (sandrune_mobile_gpu_text_equals(value, "cpu") || sandrune_mobile_gpu_text_equals(value, "none")) {
        return SANDRUNE_MOBILE_GPU_OVERRIDE_CPU;
    }
    return SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO;
}

/*
 * Selects at most one GPU device from the enumerated candidates.
 * Candidates whose backend is neither Vulkan nor OpenCL, or that carry a null
 * device handle (not bindable), never win. The first bindable candidate per
 * backend wins, so enumeration order decides between duplicate device views.
 */
inline sandrune_mobile_gpu_selection_t sandrune_mobile_gpu_select(
        const std::vector<sandrune_mobile_gpu_candidate_t> & candidates,
        const sandrune_mobile_gpu_override_kind override_kind) {
    sandrune_mobile_gpu_selection_t sel;
    const sandrune_mobile_gpu_candidate_t * first[3] = { nullptr, nullptr, nullptr };
    std::string family_text;
    for (const auto & c : candidates) {
        if ((c.backend != SANDRUNE_MOBILE_GPU_BACKEND_VULKAN &&
             c.backend != SANDRUNE_MOBILE_GPU_BACKEND_OPENCL) || !c.device) {
            continue;
        }
        if (!first[c.backend]) {
            first[c.backend] = &c;
        }
        if (family_text.empty()) {
            family_text = c.vendor_renderer;
        }
    }
    const bool has_vulkan = first[SANDRUNE_MOBILE_GPU_BACKEND_VULKAN] != nullptr;
    const bool has_opencl = first[SANDRUNE_MOBILE_GPU_BACKEND_OPENCL] != nullptr;

    sandrune_mobile_gpu_backend_kind want = SANDRUNE_MOBILE_GPU_BACKEND_NONE;
    const char * reason = "no gpu backend available";
    bool automatic = true;

    if (override_kind == SANDRUNE_MOBILE_GPU_OVERRIDE_CPU) {
        reason = "explicit override: cpu";
        automatic = false;
    } else if (override_kind == SANDRUNE_MOBILE_GPU_OVERRIDE_VULKAN && has_vulkan) {
        want = SANDRUNE_MOBILE_GPU_BACKEND_VULKAN;
        reason = "explicit override: vulkan";
        automatic = false;
    } else if (override_kind == SANDRUNE_MOBILE_GPU_OVERRIDE_OPENCL && has_opencl) {
        want = SANDRUNE_MOBILE_GPU_BACKEND_OPENCL;
        reason = "explicit override: opencl";
        automatic = false;
    }

    if (automatic) {
        if (sandrune_mobile_gpu_is_adreno(family_text)) {
            if (has_opencl) {
                want = SANDRUNE_MOBILE_GPU_BACKEND_OPENCL;
                reason = "adreno: prefer opencl";
            } else if (has_vulkan) {
                want = SANDRUNE_MOBILE_GPU_BACKEND_VULKAN;
                reason = "adreno: opencl absent, vulkan fallback";
            } else {
                reason = "adreno: no gpu backend available";
            }
        } else if (has_vulkan) {
            want = SANDRUNE_MOBILE_GPU_BACKEND_VULKAN;
            reason = "non-adreno: prefer vulkan";
        } else if (has_opencl) {
            want = SANDRUNE_MOBILE_GPU_BACKEND_OPENCL;
            reason = "non-adreno: vulkan absent, opencl fallback";
        } else {
            reason = "no gpu backend available";
        }
    }

    const sandrune_mobile_gpu_candidate_t * chosen =
        (want == SANDRUNE_MOBILE_GPU_BACKEND_VULKAN) ? first[SANDRUNE_MOBILE_GPU_BACKEND_VULKAN] :
        (want == SANDRUNE_MOBILE_GPU_BACKEND_OPENCL) ? first[SANDRUNE_MOBILE_GPU_BACKEND_OPENCL] : nullptr;
    if (chosen) {
        sel.backend = want;
        sel.device = chosen->device;
        sel.index = chosen->index;
        sel.vendor_renderer = chosen->vendor_renderer;
    }
    sel.reason = reason;
    return sel;
}

/* Invariant helper: a selection binds at most one GPU device (0 on CPU). */
inline size_t sandrune_mobile_gpu_selected_count(const sandrune_mobile_gpu_selection_t & sel) {
    return (sel.backend == SANDRUNE_MOBILE_GPU_BACKEND_NONE) ? 0U : 1U;
}

#endif /* SANDRUNE_MOBILE_GPU_SELECT_H */
