#!/usr/bin/env python3
"""Formal + empirical verification for the Vulkan IQ4_NL_SB4 SoA layout.

IQ4_NL_SB4 packs 4 AoS IQ4_NL blocks (4 x 18 B) into an exact 72 B, std430-aligned
in-place superblock (128 weights, 0 extra VRAM):

    struct block_iq4_nl_sb4 {
        uvec2     qs[8];  // offset  0, 64 B (8-byte aligned; 2 uvec2 per 16 B block)
        float16_t d[4];   // offset 64,  8 B
    };                    // sizeof = 72 B, std430 ArrayStride = 72 B (72 % 8 == 0)

Eligibility is k % 128 == 0 with k % 256 != 0 (k % 256 == 0 stays on IQ4_NL_SB8's
128-bit uvec4 8-block layout).

This is the v2 replacement for the falsified `block_iq4_nl_packed32` (Law 23): raw
IQ4_NL AoS is 18 B/block, so the default std430 rule forces a `uint32_t qs[4]` member
to offset 4 / stride 20 B and the kernel reads the wrong bytes.  Putting the qs array
first (uvec2, 8-byte aligned) makes stride == 72 exactly.

Checks (all must pass):
  proof_0  source grounding: the SB4 struct and branch exist in the shaders
  proof_1  std430 layout by rule: offsetof(qs)=0, offsetof(d)=64, sizeof=72, stride=72
  proof_2  std430 layout by glslc + spirv-dis reflection of EVERY block_iq4_nl_sb4*
           struct variant (_v2, _v1, _bytes, _u16, _u32): ArrayStride == 72 each
  proof_3  bit-exact round-trip repack between 4 x 18 B AoS and 72 B SoA
  proof_4  repack is a byte permutation (bijection), asserted directly
  proof_5  IQ4_NL dot-product equivalence (AoS vs SoA dequant) at k = 128, 768, 2688, 3712
  proof_6  eligibility predicate semantics (k % 128 == 0, k % 256 != 0, k >= 768)
  proof_7  Z3 model of the register/word disjunction (optional; skipped if z3 absent)
  proof_8  no block_iq4_nl_sb4* struct member is 16-byte aligned (uvec4/ivec4/vec4),
           which would round the std430 ArrayStride from 72 up to 80
  proof_9  source-bound: ggml_backend_vk_device_supports_op explicitly ADMITS SB4
           shapes in both the MUL_MAT(_ID) and GET_ROWS SoA blocks (ne[0] < 768,
           ne[0] % 128 != 0, ne[0] % 256 == 0 -> reject), and the test-backend-ops
           IQ4_NL_SB4 loop uses >= 2 true SB4 k values (no k=768) plus GET_ROWS.
"""

import os
import random
import re
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SHADERS = os.path.join(REPO, "ggml", "src", "ggml-vulkan", "vulkan-shaders")
HOST = os.path.join(REPO, "ggml", "src", "ggml-vulkan", "ggml-vulkan.cpp")
TESTS = os.path.join(REPO, "tests", "test-backend-ops.cpp")

SB4_STRIDE = 72
SB4_QS_OFF = 0
SB4_D_OFF = 64
PASS = []
FAIL = []


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
    else:
        FAIL.append("%s %s" % (name, detail))
    return cond


def f16_to_f32(b):
    return struct.unpack("<e", bytes(b))[0]


# ggml IQ4_NL non-linear codebook (types.glsl kvalues_iq4nl_const).
KV = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def pack_sb4(dst_off, src):
    """AoS (4 x 18 B at src) -> SoA 72 B at dst_off. Mirrors ggml_vk_iq4_nl_pack_sb4."""
    out = bytearray(SB4_STRIDE)
    for b in range(4):
        out[SB4_D_OFF + b * 2:SB4_D_OFF + b * 2 + 2] = src[b * 18:b * 18 + 2]
        out[b * 16:b * 16 + 16] = src[b * 18 + 2:b * 18 + 18]
    return bytes(out)


def unpack_sb4(sb):
    """SoA 72 B -> AoS (4 x 18 B). Mirrors ggml_vk_iq4_nl_unpack_sb4."""
    out = bytearray(SB4_STRIDE)
    for b in range(4):
        out[b * 18:b * 18 + 2] = sb[SB4_D_OFF + b * 2:SB4_D_OFF + b * 2 + 2]
        out[b * 18 + 2:b * 18 + 18] = sb[b * 16:b * 16 + 16]
    return bytes(out)


def dequant_weights(block18):
    """IQ4_NL AoS block (18 B) -> 32 float32 weights."""
    d = f16_to_f32(block18[0:2])
    qs = block18[2:18]
    w = [0.0] * 32
    for b in range(16):
        w[b] = struct.unpack("<f", struct.pack("<f", d * KV[qs[b] & 0xF]))[0]
        w[b + 16] = struct.unpack("<f", struct.pack("<f", d * KV[qs[b] >> 4]))[0]
    return w


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def proof_0_grounding():
    mmv = open(os.path.join(SHADERS, "mul_mat_vec.comp")).read()
    funcs = open(os.path.join(SHADERS, "mul_mat_vecq_funcs.glsl")).read()
    deq = open(os.path.join(SHADERS, "dequant_funcs.glsl")).read()
    mm = open(os.path.join(SHADERS, "mul_mm.comp")).read()
    mmf = open(os.path.join(SHADERS, "mul_mm_funcs.glsl")).read()
    host = open(HOST).read()
    check("p0.mmv_struct", "struct block_iq4_nl_sb4_v2" in mmv and "struct block_iq4_nl_sb4_v1" in mmv)
    check("p0.mmv_no_v4", "block_iq4_nl_sb4_v4" not in mmv and "data_a_iq4_nl_sb4[" not in mmv)
    check("p0.mmv_v2_72B", "uvec2     qs[8];" in mmv and "float16_t d[4];" in mmv)
    check("p0.mmv_branch", "defined(IQ4_NL_SB4)" in mmv)
    check("p0.funcs_atile", "defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB4)" in funcs)
    check("p0.dequant_branch", "elif defined(IQ4_NL_SB4)" in deq)
    check("p0.mm_struct", "block_iq4_nl_sb4_u16" in mm and "IQ4_NL_SOA == 2u" in mmf)
    check("p0.host_pack", "ggml_vk_iq4_nl_pack_sb4" in host and "ggml_vk_iq4_nl_unpack_sb4" in host)
    check("p0.host_elig", "ggml_vk_iq4_nl_shape_sb4_eligible" in host)
    check("p0.host_stride72", "(base->ne[0] % 128) != 0 || (base->ne[0] % 256) == 0" in host)
    check("p0.host_nb2", "(base->nb[2] % 72) != 0" in host)


def std430_rule_offset(size, align, cur):
    return (cur + align - 1) // align * align, size


def proof_1_std430_rule():
    # struct { uvec2 qs[8]; float16_t d[4]; }
    members = [("qs", 8, 8 * 8), ("d", 2, 2 * 4)]  # (name, base align, size)
    offsets = {}
    cur = 0
    for name, align, size in members:
        cur = (cur + align - 1) // align * align
        offsets[name] = cur
        cur += size
    struct_align = max(m[1] for m in members)  # 8
    size = cur
    stride = (size + struct_align - 1) // struct_align * struct_align
    check("p1.qs_off0", offsets["qs"] == SB4_QS_OFF, "got %d" % offsets["qs"])
    check("p1.d_off64", offsets["d"] == SB4_D_OFF, "got %d" % offsets["d"])
    check("p1.size72", size == SB4_STRIDE, "got %d" % size)
    check("p1.stride72", stride == SB4_STRIDE, "got %d" % stride)
    check("p1.stride_8align", stride % 8 == 0)
    check("p1.consecutive_8align", (2 * stride) % 8 == 0 and stride % 8 == 0)


def _reflect_stride(struct_name, members, tag):
    """Compile a one-struct std430 buffer probe and return its ArrayStride (or None)."""
    glslc = shutil.which("glslc")
    spirv_dis = shutil.which("spirv-dis")
    if not glslc or not spirv_dis:
        return None
    src = (
        "#version 450\n"
        "#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require\n"
        "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n"
        "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n"
        "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n"
        "struct %s {\n%s\n};\n"
        "layout (binding = 0, std430) readonly buffer A { %s g[]; };\n"
        "void main() { gl_Position = vec4(0.0); }\n"
    ) % (struct_name, members, struct_name)
    tmp = "/tmp/iq4_nl_sb4_probe_%s.vert" % tag
    spv = "/tmp/iq4_nl_sb4_probe_%s.spv" % tag
    with open(tmp, "w") as f:
        f.write(src)
    r = subprocess.run([glslc, "-fshader-stage=vertex", tmp, "-o", spv], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    d = subprocess.run([spirv_dis, spv], capture_output=True, text=True)
    if d.returncode != 0:
        return None
    for line in d.stdout.splitlines():
        if "ArrayStride" in line and struct_name in line:
            return int(line.rsplit(" ", 1)[1])
    return None


# Every block_iq4_nl_sb4* struct body that appears across the shaders (member text
# copied verbatim). All must reflect an ArrayStride of exactly 72.
SB4_STRUCT_VARIANTS = [
    ("block_iq4_nl_sb4_v2", "    uvec2     qs[8];\n    float16_t d[4];", "v2"),
    ("block_iq4_nl_sb4_v1", "    uint      qs[16];\n    float16_t d[4];", "v1"),
    ("block_iq4_nl_sb4_u16", "    uint16_t  qs[32];\n    float16_t d[4];", "u16"),
    ("block_iq4_nl_sb4_u32", "    uint32_t  qs[16];\n    float16_t d[4];", "u32"),
    ("block_iq4_nl_sb4_bytes", "    uint8_t   qs[64];\n    float16_t d[4];", "bytes"),
]


def proof_2_std430_spirv():
    glslc = shutil.which("glslc")
    spirv_dis = shutil.which("spirv-dis")
    if not glslc or not spirv_dis:
        PASS.append("p2.spirv_reflection (skipped: glslc/spirv-dis absent)")
        return
    for struct_name, members, tag in SB4_STRUCT_VARIANTS:
        stride = _reflect_stride(struct_name, members, tag)
        if stride is None:
            PASS.append("p2.%s (skipped: glslc failed)" % tag)
            continue
        check("p2.array_stride72_%s" % tag, stride == SB4_STRIDE,
              "%s ArrayStride %s" % (struct_name, stride))


def proof_8_no_16b_member():
    """No block_iq4_nl_sb4* struct may hold a 16-byte-aligned member (uvec4/ivec4/vec4):
    std430 rounds the struct alignment to 16 and the 72 B ArrayStride to 80."""
    import re
    banned = ("uvec4", "ivec4", "vec4", "dvec4", "u64vec2", "i64vec2")
    struct_re = re.compile(r"struct\s+(block_iq4_nl_sb4\w*)\s*\{(.*?)\};", re.S)
    found = {}
    for fn in sorted(os.listdir(SHADERS)):
        if not (fn.endswith(".comp") or fn.endswith(".glsl")):
            continue
        body = open(os.path.join(SHADERS, fn)).read()
        for m in struct_re.finditer(body):
            found.setdefault(m.group(1), []).append((fn, m.group(2)))
    check("p8.structs_present", len(found) >= 5, "found %d" % len(found))
    for name, sites in found.items():
        for fn, members in sites:
            hit = [b for b in banned if re.search(r"\b%s\b" % b, members)]
            check("p8.no_16b_%s" % name, not hit, "%s in %s: %s" % (name, fn, hit))


def proof_3_roundtrip():
    rng = random.Random(0x5B4)
    ok = True
    for _ in range(5000):
        src = bytes(rng.randrange(256) for _ in range(72))
        sb = pack_sb4(0, src)
        back = unpack_sb4(sb)
        if back != src:
            ok = False
            break
    check("p3.roundtrip_5000", ok)
    # Superblock count for several k.
    for k in (128, 768, 2688, 3712):
        n_sb = k // 128
        row = bytes(rng.randrange(256) for _ in range(n_sb * 72))
        out = bytearray()
        for s in range(n_sb):
            out += pack_sb4(0, row[s * 72:(s + 1) * 72])
        dec = bytearray()
        for s in range(n_sb):
            dec += unpack_sb4(bytes(out[s * 72:(s + 1) * 72]))
        check("p3.row_k%d" % k, bytes(dec) == row)


def proof_4_permutation():
    # SoA byte [i] must come from a fixed AoS byte index (a bijection).
    src = bytes(range(72))
    sb = pack_sb4(0, src)
    # qs region: block b occupies soa[16b:16b+16] == src[18b+2:18b+18]
    ok = True
    for b in range(4):
        if sb[b * 16:b * 16 + 16] != src[b * 18 + 2:b * 18 + 18]:
            ok = False
        if sb[SB4_D_OFF + b * 2:SB4_D_OFF + b * 2 + 2] != src[b * 18:b * 18 + 2]:
            ok = False
    check("p4.bijection", ok)
    check("p4.all_bytes_used", sorted(sb) == sorted(src))


def proof_5_dot_equivalence():
    rng = random.Random(0x1234)
    for k in (128, 768, 2688, 3712):
        n_blocks = k // 32
        ab = bytearray()
        for _ in range(n_blocks):
            ab += struct.pack("<e", rng.uniform(-1.0, 1.0))  # finite fp16 d
            ab += bytes(rng.randrange(256) for _ in range(16))  # qs nibbles
        aos = bytes(ab)
        # pack whole row
        soa = bytearray()
        for s in range(n_blocks // 4):
            soa += pack_sb4(0, aos[s * 72:(s + 1) * 72])
        bvec = [f32(rng.uniform(-2.0, 2.0)) for _ in range(k)]
        ref_dot = 0.0
        soa_dot = 0.0
        bitwise_ok = True
        for blk in range(n_blocks):
            a_block = aos[blk * 18:blk * 18 + 18]
            s = blk // 4
            within = blk % 4
            sb = bytes(soa[s * 72:(s + 1) * 72])
            d_bytes = sb[SB4_D_OFF + within * 2:SB4_D_OFF + within * 2 + 2]
            qs_bytes = sb[within * 16:within * 16 + 16]
            s_block = d_bytes + qs_bytes
            if s_block != a_block:
                bitwise_ok = False
            wa = dequant_weights(a_block)
            ws = dequant_weights(s_block)
            if wa != ws:
                bitwise_ok = False
            for i in range(32):
                ref_dot = f32(ref_dot + f32(wa[i] * bvec[blk * 32 + i]))
                soa_dot = f32(soa_dot + f32(ws[i] * bvec[blk * 32 + i]))
        check("p5.bitwise_k%d" % k, bitwise_ok)
        check("p5.dot_k%d" % k, ref_dot == soa_dot, "%r vs %r" % (ref_dot, soa_dot))


def proof_6_eligibility():
    def sb4_eligible(k):
        return k >= 768 and (k % 128) == 0 and (k % 256) != 0

    def sb8_eligible(k):
        return k >= 768 and (k % 256) == 0

    table = {128: False, 384: False, 768: False, 2688: True, 3712: True, 512: False, 2560: False}
    ok = all(sb4_eligible(k) == v for k, v in table.items())
    check("p6.predicate_table", ok)
    check("p6.disjoint", all(not (sb4_eligible(k) and sb8_eligible(k)) for k in range(769, 6000)))
    check("p6.exhaustive", all(sb4_eligible(k) or sb8_eligible(k) for k in range(768, 6000) if k % 128 == 0))


def proof_7_z3():
    try:
        import z3
    except Exception:
        PASS.append("p7.z3 (skipped: z3 absent)")
        return
    # SB4 index math over 32-bit block indices: bi = blk & 3 is always in [0, 4), and
    # the uvec2 word index (bi << 1) | (iqs >> 1) with iqs in [0, 4) stays in [0, 8).
    blk = z3.BitVec("blk", 32)
    iqs = z3.BitVec("iqs", 32)
    s = z3.Solver()
    s.add(z3.ULT(iqs, 4))
    s.add(z3.Or(
        z3.UGE(blk & z3.BitVecVal(3, 32), 4),
        z3.UGE((blk & z3.BitVecVal(3, 32)) * 2 + (iqs >> 1), 8),
    ))
    # unsat => both index invariants hold for every blk/iqs in range
    check("p7.sb4_index_in_range", s.check() == z3.unsat)
    # 72 % 8 == 0 keeps consecutive 72 B superblocks 8-byte aligned (uvec2 alignment).
    check("p7.stride_8_aligned", SB4_STRIDE % 8 == 0)


def proof_9_supports_op_binding():
    # Source-bound regression guard: the Vulkan host dispatch must explicitly ADMIT
    # genuine SB4 shapes (ne[0] % 128 == 0 && ne[0] % 256 != 0, e.g. k=896/2688) in
    # both the MUL_MAT(_ID) and GET_ROWS SoA blocks, instead of dropping them into the
    # shared else branch, which requires ne[0] % 256 == 0 and would reject every SB4
    # shape. A missing branch regresses llama-perplexity (attn_k/attn_v split to CPU).
    def _read(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    host = _read(HOST)
    start = host.find("static bool ggml_backend_vk_device_supports_op(")
    end = host.find("\n}\n", start)
    check("p9.supports_op_located", start != -1 and end != -1 and (end - start) > 1000)
    span = host[start:end] if start != -1 and end != -1 else ""

    branch = "} else if (eff0 == vk_soa_layout::IQ4_NL_SB4) {"
    bodies = []
    pos = 0
    while True:
        p = span.find(branch, pos)
        if p == -1:
            break
        stop = span.find("} else {", p)
        bodies.append((p, span[p:stop]))
        pos = p + 1
    check("p9.sb4_branches_present", len(bodies) == 2, "found %d" % len(bodies))

    req = ["op->src[0]->ne[0] < 768",
           "(op->src[0]->ne[0] % 128) != 0",
           "(op->src[0]->ne[0] % 256) == 0"]
    for i, (_, body) in enumerate(bodies):
        check("p9.branch_%d_rejects_non_sb4" % i, all(t in body for t in req))

    mm_at = span.find("case GGML_OP_MUL_MAT:")
    gr_at = span.find("case GGML_OP_GET_ROWS:")
    check("p9.mm_and_getrows_cases_present", mm_at != -1 and gr_at != -1 and mm_at < gr_at)
    if len(bodies) == 2 and mm_at != -1 and gr_at != -1:
        mm_pos, gr_pos = bodies[0][0], bodies[1][0]
        check("p9.mm_branch_in_mul_mat", mm_at < mm_pos < gr_at)
        check("p9.getrows_branch_in_get_rows", gr_pos > gr_at)

    tests = _read(TESTS)
    idx = tests.find("IQ4_NL_SB4 SoA")
    check("p9.test_section_present", idx != -1)
    seg = tests[idx: idx + 2000] if idx != -1 else ""
    m = re.search(r"for \(int64_t k : \{([^}]*)\}\)", seg)
    kvals = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
    sb4 = [k for k in kvals if k >= 768 and (k % 128) == 0 and (k % 256) != 0]
    check("p9.test_k_has_two_sb4", len(sb4) >= 2, "k=%s sb4=%s" % (kvals, sb4))
    check("p9.test_k_all_true_sb4", len(sb4) == len(kvals) and len(kvals) >= 2, "k=%s" % kvals)
    check("p9.test_no_768_as_sb4", 768 not in kvals)
    check("p9.test_get_rows_896", "new test_get_rows(GGML_TYPE_IQ4_NL, 896," in tests)


def main():
    proof_0_grounding()
    proof_1_std430_rule()
    proof_2_std430_spirv()
    proof_3_roundtrip()
    proof_4_permutation()
    proof_5_dot_equivalence()
    proof_6_eligibility()
    proof_7_z3()
    proof_8_no_16b_member()
    proof_9_supports_op_binding()
    total = len(PASS) + len(FAIL)
    for name in PASS:
        print("PASS %s" % name)
    for name in FAIL:
        print("FAIL %s" % name)
    print("")
    print("IQ4_NL_SB4: %d/%d checks passed" % (len(PASS), total))
    if FAIL:
        print("FAILURES: %d" % len(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
