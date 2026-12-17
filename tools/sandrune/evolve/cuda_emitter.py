"""Emit CUDA candidates for GGML row-major F16, Q4_K and Q8_0 weights."""

from .device_profiles import resolve_device_profile
from .gf2_layout import CuTeSwizzle, verify_layout_bijection_and_bounds

BLOCK_FORMATS = {"f16": (1, 2), "q4_K": (256, 144), "q8_0": (32, 34)}
VECTOR_OPS = ("mul_mat_vec_fp", "mul_mat_vecq")
MATRIX_OPS = ("mul_mm_scalar", "mul_mm_cm1", "mul_mmq")

LOAD_WEIGHT = {
    "f16": "return cuda_load_half(a + 2 * i);",
    "q8_0": """const auto *block = a + (i / 32) * 34;
    return cuda_load_half(block) * static_cast<signed char>(block[2 + i % 32]);""",
    "q4_K": """const auto *block = a + (i / 256) * 144;
    const unsigned group = (i % 256) / 32;
    const auto *s = block + 4;
    const unsigned scale = group < 4 ? s[group] & 63
        : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
    const unsigned minimum = group < 4 ? s[group + 4] & 63
        : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
    const unsigned packed = block[16 + (group / 2) * 32 + i % 32];
    const unsigned q = (packed >> ((group % 2) * 4)) & 15;
    return cuda_load_half(block) * scale * q - cuda_load_half(block + 2) * minimum;""",
}


def geometry(genome):
    g = genome
    for field in ("block_size", "warp_size", "num_rows", "k_unroll",
                  "bm", "bn", "bk", "k_loop_unroll", "split_k", "f16acc"):
        if type(getattr(g, field)) is not int:
            raise ValueError(f"CUDA {field} must be an integer")
    profile = resolve_device_profile(g.device_profile)
    if profile.driver_backend != "cuda" or g.warp_size != 32 or profile.warp_size != 32:
        raise ValueError("expected the runtime CUDA warp size")
    if g.op not in VECTOR_OPS + MATRIX_OPS or g.quant_type not in BLOCK_FORMATS:
        raise ValueError("unsupported CUDA operation or weight type")
    if (type(g.block_size) is not int or not g.warp_size <= g.block_size <= profile.max_workgroup_size
            or g.block_size % g.warp_size):
        raise ValueError("invalid CUDA block size")
    if g.f16acc or g.split_k != 1 or g.spec_overrides or g.lane_perm or g.swizzle_b:
        raise ValueError("unsupported CUDA specialization")
    vector = g.op in VECTOR_OPS
    if vector:
        if g.swizzle_a or not 1 <= g.num_rows <= 16 or not 1 <= g.k_unroll <= 16:
            raise ValueError("invalid CUDA vector parameters")
        return (g.block_size // g.warp_size) * g.num_rows, 1, 0, g.k_unroll
    if any(type(x) is not int or x not in (4, 8, 16, 32) for x in (g.bm, g.bn, g.bk)):
        raise ValueError("invalid CUDA tile dimensions")
    if not 1 <= g.k_loop_unroll <= 16 or 4 * (g.bm + g.bn) * g.bk > profile.max_shmem_bytes:
        raise ValueError("invalid CUDA tile unroll or shared memory")
    if g.swizzle_a is not None:
        s = g.swizzle_a
        if (not isinstance(s, CuTeSwizzle) or s.row_bits != g.bm.bit_length() - 1
                or s.col_bits != g.bk.bit_length() - 1):
            raise ValueError("invalid GF(2) CUDA tile geometry")
        proof = verify_layout_bijection_and_bounds(s)
        if not proof.passed:
            raise ValueError("invalid GF(2) CUDA tile swizzle")
    return g.bm, g.bn, g.bk, g.k_loop_unroll


def emit_cuda(g, name):
    if name not in ("candidate_a", "candidate_b"):
        raise ValueError("invalid CUDA entry point")
    bm, bn, bk, unroll = geometry(g)
    idx = g.swizzle_a.to_glsl_col_expr("row", "col") if g.swizzle_a else "col"
    code = f"""namespace {name}_params {{
constexpr unsigned BLOCK_SIZE = {g.block_size}, WARP_SIZE = {g.warp_size};
constexpr unsigned ROWS_PER_WARP = {g.num_rows}, UNROLL = {unroll};
constexpr unsigned BM = {bm}, BN = {bn}, BK = {bk};
__device__ unsigned shmem_swizzle(unsigned row, unsigned col) {{ return {idx}; }}
__device__ float weight(const unsigned char *a, size_t i) {{
    {LOAD_WEIGHT[g.quant_type]}
}}
}}
extern "C" __global__ void {name}(const unsigned char *a, const half *b, float *out,
                                      unsigned m, unsigned n, unsigned k) {{
    using namespace {name}_params;
    const unsigned tid = threadIdx.x;
    const unsigned row_base = (blockIdx.x % ((m + BM - 1) / BM)) * BM;
    const unsigned col_base = (blockIdx.x / ((m + BM - 1) / BM)) * BN;
"""
    if g.op in VECTOR_OPS:
        code += """    static_assert(BLOCK_SIZE % 32 == 0 && WARP_SIZE == 32);
    constexpr unsigned warp_mask = 0xffffffffu;
    const unsigned lane = tid % WARP_SIZE;
    const unsigned warp = tid / WARP_SIZE;
    for (unsigned r = 0; r < ROWS_PER_WARP; ++r) {
        const unsigned row = row_base + warp * ROWS_PER_WARP + r;
        if (row >= m || col_base >= n) continue;
        float sum = 0;
        #pragma unroll UNROLL
        for (unsigned j = lane; j < k; j += WARP_SIZE)
            sum = fmaf(weight(a, size_t(row) * k + j), __half2float(b[size_t(col_base) * k + j]), sum);
        for (unsigned offset = WARP_SIZE / 2; offset; offset /= 2)
            sum += __shfl_down_sync(warp_mask, sum, offset, WARP_SIZE);
        if (!lane) out[size_t(col_base) * m + row] = sum;
    }
"""
    else:
        code += """    __shared__ float tile_a[BM][BK], tile_b[BN][BK];
    constexpr unsigned CELLS = (BM * BN + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float sum[CELLS] = {};
    for (unsigned start = 0; start < k; start += BK) {
        for (unsigned i = tid; i < BM * BK; i += BLOCK_SIZE) {
            unsigned r = i / BK, j = i % BK;
            tile_a[r][shmem_swizzle(r, j)] = row_base + r < m && start + j < k
                ? weight(a, size_t(row_base + r) * k + start + j) : 0;
        }
        for (unsigned i = tid; i < BN * BK; i += BLOCK_SIZE) {
            unsigned c = i / BK, j = i % BK;
            tile_b[c][j] = col_base + c < n && start + j < k
                ? __half2float(b[size_t(col_base + c) * k + start + j]) : 0;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned i = 0; i < CELLS; ++i) {
            unsigned cell = tid + i * BLOCK_SIZE;
            if (cell >= BM * BN) continue;
            const unsigned r = cell % BM, c = cell / BM;
            #pragma unroll UNROLL
            for (unsigned j = 0; j < BK; ++j)
                sum[i] = fmaf(tile_a[r][shmem_swizzle(r, j)], tile_b[c][j], sum[i]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned i = 0; i < CELLS; ++i) {
        unsigned cell = tid + i * BLOCK_SIZE;
        unsigned row = row_base + cell % BM, col = col_base + cell / BM;
        if (cell < BM * BN && row < m && col < n) out[size_t(col) * m + row] = sum[i];
    }
"""
    return (code + "}\n").encode("ascii").decode("ascii")
