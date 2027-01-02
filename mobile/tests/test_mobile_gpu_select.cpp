/* Shift-left unit test for the shared mobile single-GPU routing policy (Adreno OpenCL vs Vulkan). */
#include "../common/sandrune_mobile_gpu_select.h"

#include <cstring>
#include <cstdlib>
#include <iostream>
#include <vector>

static void check(bool ok, const char * label) {
    if (!ok) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(1);
    }
}

static int g_vulkan_token = 0;
static int g_opencl_token = 0;

static sandrune_mobile_gpu_candidate_t make_vk(const char * name, int index = 0) {
    sandrune_mobile_gpu_candidate_t c{};
    c.vendor_renderer = name ? name : "";
    c.backend = SANDRUNE_MOBILE_GPU_BACKEND_VULKAN;
    c.device = static_cast<void *>(&g_vulkan_token);
    c.index = index;
    return c;
}

static sandrune_mobile_gpu_candidate_t make_cl(const char * name, int index = 1) {
    sandrune_mobile_gpu_candidate_t c{};
    c.vendor_renderer = name ? name : "";
    c.backend = SANDRUNE_MOBILE_GPU_BACKEND_OPENCL;
    c.device = static_cast<void *>(&g_opencl_token);
    c.index = index;
    return c;
}

static bool invariant_ok(const sandrune_mobile_gpu_selection_t & sel) {
    const bool has_backend = sel.backend != SANDRUNE_MOBILE_GPU_BACKEND_NONE;
    const bool has_device = sel.device != nullptr;
    return sandrune_mobile_gpu_selected_count(sel) <= 1U && has_backend == has_device &&
           sel.reason != nullptr && sel.reason[0] != '\0';
}

int main() {
    struct Case {
        const char * label;
        std::vector<sandrune_mobile_gpu_candidate_t> candidates;
        sandrune_mobile_gpu_override_kind override_kind;
        sandrune_mobile_gpu_backend_kind expect_backend;
        void * expect_device;
    };

    void * const vk_dev = &g_vulkan_token;
    void * const cl_dev = &g_opencl_token;

    const Case cases[] = {
        {"adreno both present -> opencl", {make_vk("Adreno (TM) 740"), make_cl("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"adreno opencl missing -> vulkan", {make_vk("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"adreno both present (opencl listed first) -> opencl", {make_cl("Adreno (TM) 740"), make_vk("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"adreno neither -> cpu", {}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_NONE, nullptr},
        {"qualcomm vendor both -> opencl", {make_vk("Qualcomm Adreno 830"), make_cl("Adreno 830")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"powervr both -> vulkan", {make_vk("PowerVR BXS-4-64"), make_cl("PowerVR BXS-4-64")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"imagination both -> vulkan", {make_vk("Imagination PowerVR-A Series")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"mali both -> vulkan", {make_vk("Mali-G78 MC4"), make_cl("Mali-G78 MC4")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"immortalis both -> vulkan", {make_vk("Immortalis-G715"), make_cl("Immortalis-G715")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"xclipse both -> vulkan", {make_vk("Xclipse 920"), make_cl("Xclipse 920")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"mali vulkan missing -> opencl fallback", {make_cl("Mali-G78 MC4")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"xclipse vulkan missing -> opencl fallback", {make_cl("Xclipse 920")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"powervr neither -> cpu", {}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_NONE, nullptr},
        {"unknown gpu both -> vulkan", {make_vk("Foo Graphics 9000"), make_cl("Foo Graphics 9000")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"unknown gpu only opencl -> opencl", {make_cl("Foo Graphics 9000")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"unknown gpu neither -> cpu", {}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_NONE, nullptr},
        {"explicit override vulkan on adreno", {make_vk("Adreno (TM) 740"), make_cl("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_VULKAN, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"explicit override opencl on mali", {make_vk("Mali-G78 MC4"), make_cl("Mali-G78 MC4")}, SANDRUNE_MOBILE_GPU_OVERRIDE_OPENCL, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"explicit override cpu", {make_vk("Adreno (TM) 740"), make_cl("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_CPU, SANDRUNE_MOBILE_GPU_BACKEND_NONE, nullptr},
        {"override vulkan when vulkan absent -> auto (adreno opencl)", {make_cl("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_VULKAN, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"override opencl when opencl absent -> auto (mali vulkan)", {make_vk("Mali-G78 MC4")}, SANDRUNE_MOBILE_GPU_OVERRIDE_OPENCL, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"override vulkan with nothing present -> cpu", {}, SANDRUNE_MOBILE_GPU_OVERRIDE_VULKAN, SANDRUNE_MOBILE_GPU_BACKEND_NONE, nullptr},
        {"case-insensitive ADRENO -> opencl", {make_vk("ADRENO (TM) 750"), make_cl("ADRENO (TM) 750")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"case-insensitive QuAlCoMm -> opencl", {make_vk("QuAlCoMm Adreno"), make_cl("QuAlCoMm Adreno")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"case-insensitive MALI -> vulkan", {make_vk("MALI-G710 MC6"), make_cl("MALI-G710 MC6")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"case-insensitive POWERVR -> vulkan", {make_vk("POWERVR BXS-8-256"), make_cl("POWERVR BXS-8-256")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"case-insensitive IMMORTALIS -> vulkan", {make_vk("IMMORTALIS-G720"), make_cl("IMMORTALIS-G720")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"case-insensitive XCLIPSE -> vulkan", {make_vk("XCLIPSE 540"), make_cl("XCLIPSE 540")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"family read from second candidate when first description empty", {make_vk(""), make_cl("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"empty descriptions both present -> vulkan (non-adreno default)", {make_vk(""), make_cl("")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"candidate with null device is ignored", {make_vk("Adreno (TM) 740"), make_cl("Adreno (TM) 740"), [&] { auto c = make_cl("Adreno (TM) 740", 2); c.device = nullptr; return c; }()}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"only non-bindable opencl -> vulkan fallback", {[&] { auto c = make_cl("Adreno (TM) 740"); c.device = nullptr; return c; }(), make_vk("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
        {"gpu candidates with other backend kinds are ignored", {[] { auto c = make_vk("Adreno (TM) 740", 9); c.backend = SANDRUNE_MOBILE_GPU_BACKEND_NONE; return c; }(), make_vk("Adreno (TM) 740"), make_cl("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, SANDRUNE_MOBILE_GPU_BACKEND_OPENCL, cl_dev},
        {"duplicate vulkan views still select exactly one", {make_vk("Adreno (TM) 740", 0), make_vk("Adreno (TM) 740", 1), make_cl("Adreno (TM) 740", 2)}, SANDRUNE_MOBILE_GPU_OVERRIDE_VULKAN, SANDRUNE_MOBILE_GPU_BACKEND_VULKAN, vk_dev},
    };

    int passed = 0;
    const int total = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    for (const auto & c : cases) {
        const auto sel = sandrune_mobile_gpu_select(c.candidates, c.override_kind);
        bool ok = sel.backend == c.expect_backend && sel.device == c.expect_device && invariant_ok(sel);
        if (c.expect_backend == SANDRUNE_MOBILE_GPU_BACKEND_NONE) {
            ok = ok && sel.vendor_renderer.empty() && sel.index == -1 && sandrune_mobile_gpu_selected_count(sel) == 0U;
        } else {
            ok = ok && sandrune_mobile_gpu_selected_count(sel) == 1U;
        }
        check(ok, c.label);
        ++passed;
    }

    const auto adreno = sandrune_mobile_gpu_select({make_vk("Adreno (TM) 740"), make_cl("Adreno (TM) 740")}, SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO);
    check(adreno.index == 1 && std::strcmp(adreno.reason, "adreno: prefer opencl") == 0 &&
          adreno.vendor_renderer == "Adreno (TM) 740", "selected index/description/reason propagate from the winning candidate");
    ++passed;

    check(std::strcmp(sandrune_mobile_gpu_backend_label(SANDRUNE_MOBILE_GPU_BACKEND_VULKAN), "Vulkan") == 0 &&
          std::strcmp(sandrune_mobile_gpu_backend_label(SANDRUNE_MOBILE_GPU_BACKEND_OPENCL), "OpenCL") == 0 &&
          std::strcmp(sandrune_mobile_gpu_backend_label(SANDRUNE_MOBILE_GPU_BACKEND_NONE), "cpu") == 0, "backend labels");
    ++passed;

    check(sandrune_mobile_gpu_parse_override("vulkan") == SANDRUNE_MOBILE_GPU_OVERRIDE_VULKAN &&
          sandrune_mobile_gpu_parse_override(" OpenCL ") == SANDRUNE_MOBILE_GPU_OVERRIDE_OPENCL &&
          sandrune_mobile_gpu_parse_override("CpU") == SANDRUNE_MOBILE_GPU_OVERRIDE_CPU &&
          sandrune_mobile_gpu_parse_override("NONE") == SANDRUNE_MOBILE_GPU_OVERRIDE_CPU &&
          sandrune_mobile_gpu_parse_override("") == SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO &&
          sandrune_mobile_gpu_parse_override(nullptr) == SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO &&
          sandrune_mobile_gpu_parse_override("vulkan-ish") == SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO &&
          sandrune_mobile_gpu_parse_override("opencl,vulkan") == SANDRUNE_MOBILE_GPU_OVERRIDE_AUTO, "override parser");
    ++passed;

    check(sandrune_mobile_gpu_is_adreno("Adreno (TM) 740") && sandrune_mobile_gpu_is_adreno("QUALCOMM") &&
          sandrune_mobile_gpu_is_adreno("radreno") &&
          !sandrune_mobile_gpu_is_adreno("Mali-G78") && !sandrune_mobile_gpu_is_adreno(""), "adreno family matcher is case-insensitive substring based");
    ++passed;

    check(sandrune_mobile_gpu_text_contains("PowerVR BXS-4-64", "powervr") && !sandrune_mobile_gpu_text_contains("", "mali") &&
          !sandrune_mobile_gpu_text_contains("Mali-G78", nullptr) && !sandrune_mobile_gpu_text_contains("Mali-G78", "") &&
          !sandrune_mobile_gpu_text_contains("Mali", "Mali-G78"), "text_contains guards empty/null inputs");
    ++passed;

    check(!sandrune_mobile_gpu_text_equals("vulkan", nullptr) && !sandrune_mobile_gpu_text_equals("vulkan", "") &&
          sandrune_mobile_gpu_text_equals("VULKAN", "vulkan") && !sandrune_mobile_gpu_text_equals("vulkan", "vulkan2"),
          "text_equals is exact and case-insensitive");
    ++passed;

    std::cout << passed << "/" << (total + 6) << " mobile gpu select cases passed\n";
    return 0;
}
