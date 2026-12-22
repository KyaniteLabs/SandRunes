#if !defined(GGML_TYPE_IDS_COMP)
#define GGML_TYPE_IDS_COMP

// ggml_type enum values — must match ggml.h
#define GGML_TYPE_F32      0u
#define GGML_TYPE_F16      1u
#define GGML_TYPE_Q4_0     2u
#define GGML_TYPE_Q4_1     3u
#define GGML_TYPE_Q5_0     6u
#define GGML_TYPE_Q5_1     7u
#define GGML_TYPE_Q8_0     8u
#define GGML_TYPE_Q2_K    10u
#define GGML_TYPE_Q3_K    11u
#define GGML_TYPE_Q4_K    12u
#define GGML_TYPE_Q5_K    13u
#define GGML_TYPE_Q6_K    14u
#define GGML_TYPE_IQ2_XXS 16u
#define GGML_TYPE_IQ2_XS  17u
#define GGML_TYPE_IQ3_XXS 18u
#define GGML_TYPE_IQ1_S   19u
#define GGML_TYPE_IQ4_NL  20u
#define GGML_TYPE_IQ3_S   21u
#define GGML_TYPE_IQ2_S   22u
#define GGML_TYPE_IQ4_XS  23u
#define GGML_TYPE_IQ1_M   29u
#define GGML_TYPE_BF16    30u
#define GGML_TYPE_TQ1_0   34u
#define GGML_TYPE_TQ2_0   35u
#define GGML_TYPE_MXFP4   39u
#define GGML_TYPE_NVFP4   40u
#define GGML_TYPE_Q1_0     41u
#define GGML_TYPE_Q2_0     42u
#define GGML_TYPE_F8_E4M3  43u
#define GGML_TYPE_SPH3_KV     44u
#define GGML_TYPE_SPH2_KV     45u
#define GGML_TYPE_SPH3_PAIR64 46u
#define GGML_TYPE_SPH2_PAIR16 47u
// Virtual shader-only MmTypeA IDs - must match GGML_VK_TYPE_* in ggml-vulkan-types.h.
// Virtual shader-only MmTypeA ID for 8-block SoA superblock Q1_0 (144B aligned).
#define GGML_TYPE_Q1_0_SB8 141u
// Virtual shader-only MmTypeA ID for 8-block SoA superblock Q8_0 (272B aligned).
#define GGML_TYPE_Q8_0_SB8 142u
// Virtual shader-only MmTypeA ID for 8-block SoA superblock Q6_K (1680B aligned).
#define GGML_TYPE_Q6_K_SB8 143u
// Virtual shader-only MmTypeA ID for 8-block SoA superblock Q4_0 (144B aligned).
#define GGML_TYPE_Q4_0_SB8 144u
// Virtual shader-only MmTypeA ID for 16-block SoA superblock MXFP4 (272B aligned).
#define GGML_TYPE_MXFP4_SB16 145u
// Virtual shader-only MmTypeA ID for 8-block SoA superblock Q3_K (880B aligned).
#define GGML_TYPE_Q3_K_SB8 146u
// Virtual shader-only MmTypeA ID for 4-block SoA superblock Q2_K (336B aligned).
#define GGML_TYPE_Q2_K_SB4 147u

#endif // !defined(GGML_TYPE_IDS_COMP)
