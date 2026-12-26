#include "ggml-fitq2.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#if !defined(_WIN32) && defined(__has_include)
#if __has_include(<zlib.h>) && __has_include(<dlfcn.h>)
#include <dlfcn.h>
#include <zlib.h>
#define FITQ2_HAS_DL_ZLIB 1
#endif
#endif

static int g_checks = 0;
static int g_fails  = 0;

static void check(bool ok, const char * msg) {
    g_checks++;
    if (!ok) {
        g_fails++;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

static uint32_t load_u32_le(const uint8_t * p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t load_u16_le(const uint8_t * p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint64_t load_u64_le(const uint8_t * p) {
    return (uint64_t)load_u32_le(p) | ((uint64_t)load_u32_le(p + 4) << 32);
}

static uint16_t f32_to_f16_simple(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0)  { return (uint16_t)sign; }
    if (exp >= 31) { return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static std::vector<uint32_t> make_golden_words(const ggml_fitq2_code * c, int rvals) {
    int ns = rvals / c->V;
    int wc = 0, wf = 0;
    ggml_fitq2_ring_word_counts(c, ns, &wc, &wf);
    std::vector<uint32_t> words((size_t)(wc + wf), 0u);
    for (int i = 0; i < wc + wf; i++) {
        char key[96];
        std::snprintf(key, sizeof(key), "fitq20-golden:%s:%d:%d", c->name, rvals, i);
        uint8_t d[32];
        ggml_fitq2_sha256(key, std::strlen(key), d);
        words[(size_t)i] = load_u32_le(d);
    }
    int cpad = 32 * wc - ns * c->kS_c;
    if (cpad > 0) {
        words[(size_t)(wc - 1)] &= ~((1u << cpad) - 1u);
    }
    if (c->f_bits == 1 && (ns % 8) == 4) {
        words[(size_t)(wc + wf - 1)] &= 0x0F0F0F0Fu;
    } else if (c->f_bits == 3 && (ns % 8) == 4) {
        words[(size_t)(wc + wf - 2)] &= 0x3F3F3F3Fu;
        words[(size_t)(wc + wf - 1)] &= 0x3F3F3F3Fu;
    }
    return words;
}

static bool rowwise_ok(const float * got, const float * ref, int rows, int cols, double * out_margin) {
    double max_mg = 0.0;
    for (int r = 0; r < rows; r++) {
        double dmax = 0.0, rmax = 0.0;
        for (int j = 0; j < cols; j++) {
            double a = (double)got[(size_t)r * (size_t)cols + (size_t)j];
            double b = (double)ref[(size_t)r * (size_t)cols + (size_t)j];
            if (!std::isfinite(a) || !std::isfinite(b)) { *out_margin = 1e9; return false; }
            double d = std::fabs(a - b);
            if (d > dmax) { dmax = d; }
            if (std::fabs(b) > rmax) { rmax = std::fabs(b); }
        }
        if (rmax == 0.0) {
            if (dmax > 0.0) { *out_margin = 1e9; return false; }
        } else {
            double mg = dmax / (std::ldexp(1.0, -22) * rmax);
            if (mg > max_mg) { max_mg = mg; }
        }
    }
    *out_margin = max_mg;
    return max_mg <= 1.0;
}

static void test_sha_and_spec_basics(void) {
    const char * preimage =
        "{\"tensor_sha256\":{\"L0.in.q\":\"1111111111111111111111111111111111111111111111111111111111111111\","
        "\"model.layers.0.self_attn.q_proj.weight\":\"2222222222222222222222222222222222222222222222222222222222222222\"},"
        "\"tensors\":{\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"role\":\"signs\",\"shape\":[16]},"
        "\"model.layers.0.self_attn.q_proj.weight\":{\"code\":\"fq0p5\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,"
        "\"role\":\"attn\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":\"L0.in.q\","
        "\"tile_order\":\"input_major\",\"unit\":\"3f40bff2\"}}}";
    char hex[65];
    ggml_fitq2_sha256_hex(preimage, std::strlen(preimage), hex);
    check(std::strcmp(hex, "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57") == 0,
          "FORMAT.md normative v2 weights_sha256 preimage");

    char uhex[9];
    ggml_fitq2_unit_to_be_hex(ggml_fitq2_code_default_unit(ggml_fitq2_code_by_name("fq0p5")), uhex);
    check(std::strcmp(uhex, "3f40bff2") == 0, "unit_to_be_hex fq0p5 -> 3f40bff2");

    const char * bad_names[] = { "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "fq7", "", nullptr };
    for (const char * bn : bad_names) {
        check(ggml_fitq2_code_by_name(bn) == nullptr, "refuse legacy/invalid code name");
    }

    uint32_t zeros[48] = { 0 };
    uint8_t q[256];
    const ggml_fitq2_code * codes = ggml_fitq2_codes();
    for (int ci = 0; ci < GGML_FITQ2_NUM_CODES; ci++) {
        check(ggml_fitq2_decode_ring_u8(&codes[ci], zeros, 256, q) == 0, "all-zero decode ok");
        bool allz = true;
        for (int i = 0; i < 256; i++) { if (q[i] != 0) { allz = false; } }
        check(allz, "all-zero ring invariant");
    }

    uint32_t bad[24] = { 0 };
    check(ggml_fitq2_check_pad_bits(ggml_fitq2_code_by_name("fq0p5"), bad, 32) != 0, "V16 ring 32 refused");
    check(ggml_fitq2_check_pad_bits(ggml_fitq2_code_by_name("fq0p5"), bad, 96) != 0, "V16 ring 96 refused");
    bad[7] = 1u;
    check(ggml_fitq2_check_pad_bits(ggml_fitq2_code_by_name("fq2p5"), bad, 96) != 0, "fq2p5 coarse pad refused");
    std::memset(bad, 0, sizeof(bad));
    bad[5] = 1u;
    check(ggml_fitq2_check_pad_bits(ggml_fitq2_code_by_name("fq1p75"), bad, 96) != 0, "fq1p75 coarse pad refused");
    std::memset(bad, 0, sizeof(bad));
    check(ggml_fitq2_check_pad_bits(ggml_fitq2_code_by_name("fq5"), bad, 112) != 0, "fq5 non-32 ring refused");
    check(ggml_fitq2_check_pad_bits(ggml_fitq2_code_by_name("fq3"), bad, 144) != 0, "fq3 non-32 ring refused");
    check(ggml_fitq2_check_safetensors_alignment(248, 16384, 0, 1024, true), "safetensors valid 256B/16KiB");
    check(!ggml_fitq2_check_safetensors_alignment(240, 16384, 0, 1024, true), "safetensors bad header align");
    check(!ggml_fitq2_check_safetensors_alignment(248, 16000, 0, 1024, true), "safetensors bad shard 16KiB");
    check(!ggml_fitq2_check_safetensors_alignment(248, 16384, 64, 512, false), "safetensors >=256B unaligned");
    check(!ggml_fitq2_check_safetensors_alignment(248, 16384, 64, 16, true), "safetensors require_256 unaligned");
    check(ggml_fitq2_check_safetensors_alignment(248, 16384, 64, 16, false), "safetensors tiny <256B allowed");
}

static void test_19_golden_rings(void) {
    struct ring_vec { const char * name; int rvals; const char * q_sha; const char * w_sha; };
    static const ring_vec VECS[19] = {
        { "fq0p5",  256, "3429ee2871be9cf87cdd1c86f3bf12aa5a5a8933e323b4ea5754c44c044dfb92", "db92132b017a229577b1e86c84df546eb00bdfa33c28afc78595553c8c6776a9" },
        { "fq0p75", 256, "d97f0acf9dcd636e22eb5553d94a9aa2ce1f0b2023a17e0346d8e122a236d624", "3742292957419f19d8c1ae6e2e85f55d576effa08b92049db6a93f4dad9714f2" },
        { "fq1",    256, "f58d5cefb38d2e882c843b8f4ea21bcc358c6765b84bca8da6fae498e023360d", "cafe50c694ed70a8848967f88886984f409fe7706777c40549810313afa695cf" },
        { "fq1p25", 256, "e9d1f5d10a68711ce0cb6c231580ef56aed203aea301e244e657fc2ed954f23f", "bf0f9d2fbd02d2b68c835840e3fa89920ee21cc88967ad95d679e6971c7113d0" },
        { "fq1p5",  256, "ac68a90634368983c8dd08d9459e71377a12a6ee95f1bb81f3addd0a9108731b", "a9456a42e072707f9b44d0b0da685593781ebaced0c9962da779d0a5437b6fe0" },
        { "fq1p75", 256, "0c83bae2730eed22f59ef54458fbdeb629446e25dd3ac84178da4b7712319ed8", "f31df6f827422d9e9b9085458d760f702ed85c3afbd1d19f6e7a5345dd3ee942" },
        { "fq2",    256, "7049d735be08f3ce2208a3d3211076409f632a75b0a5a1c4f35c6db107648483", "fa844e8900a9e4ab643fd2846923ae66c083c53a67eb9b810a73bf65f868e101" },
        { "fq2p5",  256, "d2317eb2897cf5b9af89a75592897b45fdb4dd0eeff9dec43d2f528ad1418c75", "3c99eac242710b15eb70c1b53816e3458feb483ab1687b8b67654de29e9037a0" },
        { "fq3",    256, "0058c66473e856b9d54c8195dc0c931c81fb22f7cfaf1d38761be0f9563d1f4c", "bfdd43dd445201fdc056ebebb2de3590f55fda81b882e9f4dbc6613c02f66653" },
        { "fq3p5",  256, "798bdbc502329de4ac41e9bacbeffd9691695d90c3565417fa54915e96e81f2e", "55845df8613888b0b435763cea232e78c16a1d47d7c2ba0af2ab310999326bb1" },
        { "fq4",    256, "cba908ecff26861cc2b2bdedc98641d49cd94ed4879a0f7d15ae75f2b3d2a719", "ea2c76224546de5b09e9579ce3c7f94f2f04ff542be4bee9a2c6930cd58b614d" },
        { "fq4p5",  256, "74adc82d45f07c60c9f1e33ac646e7d6e338b65bce0f21c4077f7a27842804e7", "9a393ddc4079338fddcb0f92315c09ba3c6c562fc237f9e19140a1d87254caaa" },
        { "fq5",    256, "0ba037af22e7e1025fd4af23c4683e46b8f0ed85ed41b0f8660612ff1e731531", "159d5734e96efa6e9e92d3a58b27653237d4a9fd012d05501cedaf12fc7b1ac7" },
        { "fq5p5",  256, "892e16325c5761d9eb48133cd98d20a2f93f232084a06d7a9d749004bcd7b5b9", "43e36da55f217e9122c2eaa5d749fc68f4a165cf1ff64acc033e8efbcac44389" },
        { "fq6",    256, "380201c357e5f8a0742edc7ec8ba8c4578319f4aaeea068b0f0fdaf5901e57b2", "cec9ca152fcd8fcb7ba9c4471348e09f6c4cb616f94a66edb7f412990d02a232" },
        { "fq0p5",   64, "6f6e39c58139fb66d2374fb37f4b732f423dbe9e19f4aeb404494c4409065ff9", "2a351ce1686c53b1c2698698ee49ff9fca8fe96c96bcc1720a3bf27393da3984" },
        { "fq0p75", 192, "44c68b1d8cd41f1409eec85ea46790b77e29981dd08e1b97cc035f883e8da16c", "c881691608d590bab71c8fab20ea6b8f41bfec33f443d4a56ea1ec347815a157" },
        { "fq1",    160, "2fb0bd800db4ff216d639ca9058fae43e4e0f7e21d44414fb47e3c29cbdae29c", "19e224ff303f92c959100f836107a535619be387c0e2b3febeee62bca559dddb" },
        { "fq5p5",  128, "f367341652c530b82572198630069d21bce4b85b72ecce73c287349c3d2fc0fa", "a7219cb21457c301dc7454b0b02c746dd4d0b7c27324967a1cd25a9381eb35bf" },
    };
    uint8_t q[256];
    float wf[256];
    char qh[65], wh[65];
    for (int i = 0; i < 19; i++) {
        const ggml_fitq2_code * c = ggml_fitq2_code_by_name(VECS[i].name);
        check(c != nullptr, VECS[i].name);
        auto w = make_golden_words(c, VECS[i].rvals);
        check(ggml_fitq2_check_pad_bits(c, w.data(), VECS[i].rvals) == 0, "golden ring pad ok");
        check(ggml_fitq2_decode_ring_u8(c, w.data(), VECS[i].rvals, q) == 0, "golden ring decode ok");
        ggml_fitq2_sha256_hex(q, (size_t)VECS[i].rvals, qh);
        check(std::strcmp(qh, VECS[i].q_sha) == 0, "golden ring q_sha256 0-ULP");
        float u = ggml_fitq2_code_default_unit(c);
        for (int j = 0; j < VECS[i].rvals; j++) {
            wf[j] = (((float)q[j] - c->centre) * u) * 0.1375f;
        }
        ggml_fitq2_sha256_hex(wf, (size_t)VECS[i].rvals * sizeof(float), wh);
        check(std::strcmp(wh, VECS[i].w_sha) == 0, "golden ring w_f32_sha256 0-ULP");
    }

    /* Verify packedrow full + short tail ring (fq0p5 d=320 = 256 + 64) */
    const ggml_fitq2_code * c0 = ggml_fitq2_code_by_name("fq0p5");
    auto w256 = make_golden_words(c0, 256);
    auto w64  = make_golden_words(c0, 64);
    std::vector<uint32_t> prow = w256;
    prow.insert(prow.end(), w64.begin(), w64.end());
    uint16_t sc16 = f32_to_f16_simple(0.5f);
    std::vector<float> pw(320, 0.0f);
    check(ggml_fitq2_decode_packedrow_f32(c0, prow.data(), &sc16, ggml_fitq2_code_default_unit(c0), 1, 320, pw.data()) == 0,
          "decode_packedrow_f32 full+tail");
    check(ggml_fitq2_decode_ring_u8(c0, w64.data(), 64, q) == 0, "tail ref decode");
    float tail0 = (((float)q[0] - c0->centre) * ggml_fitq2_code_default_unit(c0)) * 0.5f;
    check(pw[256] == tail0, "packedrow tail value bit-exact");
}

static void test_a8_and_fwht_and_matmul(void) {
    /* A8 ties-to-even + 1e-8 zero floor */
    float x[256] = { 0 };
    x[0] = 127.0f; x[1] = 0.5f; x[2] = 1.5f; x[3] = 2.5f;
    x[4] = -0.5f;  x[5] = -1.5f; x[6] = -2.5f; x[7] = -127.0f;
    int8_t aq[256]; float asc[2]; int32_t bsum[2];
    check(ggml_fitq2_quantize_a8_block(x, 1, 256, 128, aq, asc, bsum) == 0, "quantize_a8_block ok");
    check(aq[0] == 127 && aq[1] == 0 && aq[2] == 2 && aq[3] == 2 &&
          aq[4] == 0 && aq[5] == -2 && aq[6] == -2 && aq[7] == -127, "A8 ties-to-even exact");
    check(asc[0] == 1.0f && asc[1] == (1e-8f / 127.0f) && bsum[0] == 0 && bsum[1] == 0, "A8 1e-8 zero floor + bsum");

    /* FWHT involution + invalid block rejections */
    double hbuf[64], href[64];
    for (int i = 0; i < 64; i++) { hbuf[i] = href[i] = std::sin((double)i * 0.7); }
    check(ggml_fitq2_fwht_f64(hbuf, 64, 0) != 0 && ggml_fitq2_fwht_f64(hbuf, 64, 3) != 0 &&
          ggml_fitq2_fwht_f64(hbuf, 48, 32) != 0, "fwht rejects invalid block");
    check(ggml_fitq2_fwht_f64(hbuf, 64, 32) == 0 && ggml_fitq2_fwht_f64(hbuf, 64, 32) == 0, "fwht f64 twice");
    double herr = 0.0;
    for (int i = 0; i < 64; i++) {
        if (!std::isfinite(hbuf[i]) || !std::isfinite(href[i])) {
            herr = std::numeric_limits<double>::infinity();
            break;
        }
        herr = std::fmax(herr, std::fabs(hbuf[i] - href[i]));
    }
    check(herr < 1e-13, "fwht involution");

    /* Direct-INT8 mul_mat_a8 vs unrotated FP64->FP32 reference across all 15 codes + plain8 */
    const int M = 2, N = 32, K = 128, ROT = 32;
    std::vector<float> X((size_t)M * (size_t)K);
    for (int i = 0; i < M * K; i++) { X[(size_t)i] = std::sin((float)i * 0.37f) + 0.3f * std::cos((float)i * 1.13f); }
    uint32_t sig_in[4]  = { 0xA55A3C19u, 0x12345678u, 0x9ABCDEF0u, 0x0F0F55AAu };
    uint32_t sig_out[1] = { 0x69C3A51Eu };
    std::vector<float> s_row((size_t)N);
    for (int r = 0; r < N; r++) { s_row[(size_t)r] = 0.05f + 0.004f * (float)r; }

    /* Precompute A8 for dot_u8 vs dot_s8 check */
    std::vector<float> X_rot = X;
    for (int ti = 0; ti < M; ti++) {
        ggml_fitq2_apply_signs_f32(&X_rot[(size_t)ti * K], K, sig_in);
        ggml_fitq2_fwht_f32(&X_rot[(size_t)ti * K], K, ROT);
    }
    std::vector<int8_t> Xq((size_t)M * K);
    std::vector<float> Xsc((size_t)M);
    std::vector<int32_t> Xbs((size_t)M);
    ggml_fitq2_quantize_a8_block(X_rot.data(), M, K, 128, Xq.data(), Xsc.data(), Xbs.data());

    const ggml_fitq2_code * codes = ggml_fitq2_codes();
    for (int ci = 0; ci < GGML_FITQ2_NUM_CODES; ci++) {
        const ggml_fitq2_code * c = &codes[ci];
        int nt_n = N / 16, nt_k = K / 16;
        std::vector<uint32_t> streams((size_t)nt_k * (size_t)nt_n * (size_t)c->W);
        auto base_w = make_golden_words(c, 256);
        for (int tk = 0; tk < nt_k; tk++) {
            for (int tn = 0; tn < nt_n; tn++) {
                uint32_t salt = (uint32_t)((tk * 17 + tn * 31 + ci * 7) * 0x9E3779B9u);
                for (int wi = 0; wi < c->W; wi++) {
                    streams[((size_t)tk * nt_n + tn) * c->W + wi] = base_w[(size_t)wi] ^ (salt + (uint32_t)wi * 0x1010101u);
                }
            }
        }
        float unit = ggml_fitq2_code_default_unit(c);
        std::vector<uint8_t> qu8((size_t)N * K);
        check(ggml_fitq2_decode_packed_u8(c, streams.data(), N, K, qu8.data()) == 0, "decode_packed_u8");

        /* Unrotated FP64->FP32 reference W = diag(s_out) H_out W_tilde H_in diag(s_in) */
        std::vector<double> W((size_t)N * K);
        for (int r = 0; r < N; r++) {
            for (int col = 0; col < K; col++) {
                float wt = (((float)qu8[(size_t)r * K + col] - c->centre) * unit) * s_row[(size_t)r];
                W[(size_t)r * K + col] = (double)wt;
            }
            ggml_fitq2_fwht_f64(&W[(size_t)r * K], K, ROT);
            ggml_fitq2_apply_signs_f64(&W[(size_t)r * K], K, sig_in);
        }
        std::vector<double> colv((size_t)N);
        for (int col = 0; col < K; col++) {
            for (int r = 0; r < N; r++) { colv[(size_t)r] = W[(size_t)r * K + col]; }
            ggml_fitq2_fwht_f64(colv.data(), N, ROT);
            ggml_fitq2_apply_signs_f64(colv.data(), N, sig_out);
            for (int r = 0; r < N; r++) { W[(size_t)r * K + col] = (double)(float)colv[(size_t)r]; }
        }
        std::vector<float> y_ref((size_t)M * N, 0.0f), y_got((size_t)M * N, 0.0f);
        for (int ti = 0; ti < M; ti++) {
            for (int r = 0; r < N; r++) {
                double s = 0.0;
                for (int col = 0; col < K; col++) { s += (double)X[(size_t)ti * K + col] * W[(size_t)r * K + col]; }
                y_ref[(size_t)ti * N + r] = (float)s;
            }
        }
        check(ggml_fitq2_mul_mat_a8(c, streams.data(), s_row.data(), unit, sig_in, sig_out, ROT, ROT, 128, X.data(), M, N, K, y_got.data()) == 0,
              "mul_mat_a8 ok");
        double num = 0.0, den = 0.0;
        for (int i = 0; i < M * N; i++) {
            double d = (double)y_got[(size_t)i] - (double)y_ref[(size_t)i];
            num += d * d;
            den += (double)y_ref[(size_t)i] * (double)y_ref[(size_t)i];
        }
        check(std::sqrt(num) / std::fmax(1e-12, std::sqrt(den)) < 0.05, "mul_mat_a8 vs FP64 ref rel_err < 0.05");

        if (c->centre >= 64.0f) {
            std::vector<int32_t> du((size_t)M * N), ds((size_t)M * N);
            check(ggml_fitq2_dot_packed_a8_blocks(c, streams.data(), Xq.data(), M, N, K, 128, du.data(), false) == 0, "dot_u8");
            check(ggml_fitq2_dot_packed_a8_blocks(c, streams.data(), Xq.data(), M, N, K, 128, ds.data(), true) == 0, "dot_s8");
            bool id_ok = true;
            for (int ti = 0; ti < M; ti++) {
                for (int r = 0; r < N; r++) {
                    if (ds[(size_t)ti * N + r] != du[(size_t)ti * N + r] - 128 * Xbs[(size_t)ti]) { id_ok = false; }
                }
            }
            check(id_ok, "exact dot_s8 == dot_u8 - 128 * block_sum");
        }
    }

    /* plain8 matmul vs FP64->FP32 reference */
    std::vector<uint8_t> p8((size_t)N * K);
    for (int i = 0; i < N * K; i++) { p8[(size_t)i] = (uint8_t)((i * 37 + 13) & 0xFF); }
    std::vector<double> Wp((size_t)N * K);
    for (int r = 0; r < N; r++) {
        for (int col = 0; col < K; col++) {
            Wp[(size_t)r * K + col] = (double)(s_row[(size_t)r] * ((float)p8[(size_t)r * K + col] - 128.0f));
        }
        ggml_fitq2_fwht_f64(&Wp[(size_t)r * K], K, ROT);
        ggml_fitq2_apply_signs_f64(&Wp[(size_t)r * K], K, sig_in);
    }
    std::vector<float> yp_ref((size_t)M * N), yp_got((size_t)M * N);
    for (int ti = 0; ti < M; ti++) {
        for (int r = 0; r < N; r++) {
            double s = 0.0;
            for (int col = 0; col < K; col++) { s += (double)X[(size_t)ti * K + col] * (double)(float)Wp[(size_t)r * K + col]; }
            yp_ref[(size_t)ti * N + r] = (float)s;
        }
    }
    check(ggml_fitq2_mul_mat_plain8_a8(p8.data(), s_row.data(), sig_in, nullptr, ROT, 1, 128, X.data(), M, N, K, yp_got.data()) == 0,
          "mul_mat_plain8_a8 ok");
    double pnum = 0.0, pden = 0.0;
    for (int i = 0; i < M * N; i++) {
        double d = (double)yp_got[(size_t)i] - (double)yp_ref[(size_t)i];
        pnum += d * d; pden += (double)yp_ref[(size_t)i] * (double)yp_ref[(size_t)i];
    }
    check(std::sqrt(pnum) / std::fmax(1e-12, std::sqrt(pden)) < 0.05, "plain8 vs FP64 ref rel_err < 0.05");
}

static bool read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { return false; }
    std::streamsize sz = f.tellg();
    if (sz < 0) { return false; }
    f.seekg(0, std::ios::beg);
    out.resize((size_t)sz);
    return sz == 0 || (bool)f.read(reinterpret_cast<char *>(out.data()), sz);
}

static bool extract_json_string(const std::string & s, size_t from, const std::string & key, std::string & out) {
    size_t k = s.find("\"" + key + "\"", from);
    if (k == std::string::npos) { return false; }
    size_t c = s.find(':', k + key.size() + 2);
    if (c == std::string::npos) { return false; }
    size_t q1 = s.find('"', c + 1);
    if (q1 == std::string::npos) { return false; }
    size_t q2 = s.find('"', q1 + 1);
    if (q2 == std::string::npos) { return false; }
    out = s.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

static bool extract_json_u64_pair(const std::string & s, size_t from, const std::string & key, uint64_t & a, uint64_t & b) {
    size_t k = s.find("\"" + key + "\"", from);
    if (k == std::string::npos) { return false; }
    size_t lb = s.find('[', k + key.size() + 2);
    if (lb == std::string::npos) { return false; }
    char * end1 = nullptr;
    a = std::strtoull(s.c_str() + lb + 1, &end1, 10);
    if (!end1) { return false; }
    while (*end1 == ' ' || *end1 == ',') { end1++; }
    char * end2 = nullptr;
    b = std::strtoull(end1, &end2, 10);
    return end2 != end1;
}

static bool extract_json_double(const std::string & s, size_t from, const std::string & key, double & out) {
    size_t k = s.find("\"" + key + "\"", from);
    if (k == std::string::npos) { return false; }
    size_t c = s.find(':', k + key.size() + 2);
    if (c == std::string::npos) { return false; }
    char * end = nullptr;
    out = std::strtod(s.c_str() + c + 1, &end);
    return end != s.c_str() + c + 1;
}

struct st_file {
    std::vector<uint8_t> raw;
    uint64_t hdr_len = 0;
    uint64_t base_off = 0;
    std::string hdr_json;

    bool load(const std::string & path) {
        if (!read_file_bytes(path, raw) || raw.size() < 8) { return false; }
        hdr_len = load_u64_le(raw.data());
        base_off = 8ull + hdr_len;
        if (base_off > raw.size()) { return false; }
        hdr_json.assign(reinterpret_cast<const char *>(raw.data() + 8), (size_t)hdr_len);
        return true;
    }

    const uint8_t * span(const std::string & tname, uint64_t & len_out, bool req256) const {
        size_t pos = hdr_json.find("\"" + tname + "\"");
        if (pos == std::string::npos) { return nullptr; }
        uint64_t lo = 0, hi = 0;
        if (!extract_json_u64_pair(hdr_json, pos, "data_offsets", lo, hi) || hi < lo) { return nullptr; }
        len_out = hi - lo;
        if (!ggml_fitq2_check_safetensors_alignment(hdr_len, (uint64_t)raw.size(), lo, len_out, req256)) { return nullptr; }
        return raw.data() + base_off + lo;
    }
};

#ifdef FITQ2_HAS_DL_ZLIB
static bool load_npz_entry(const std::vector<uint8_t> & zip, const std::string & entry_name, std::vector<uint8_t> & npy_payload) {
    size_t eocd = std::string::npos;
    size_t start = zip.size() > 65557 ? zip.size() - 65557 : 0;
    for (size_t i = zip.size() - 22; i >= start; i--) {
        if (load_u32_le(&zip[i]) == 0x06054b50u) { eocd = i; break; }
        if (i == 0) { break; }
    }
    if (eocd == std::string::npos) { return false; }
    uint32_t cd_off = load_u32_le(&zip[eocd + 16]);
    uint16_t nent   = load_u16_le(&zip[eocd + 10]);
    size_t p = cd_off;
    for (uint16_t ei = 0; ei < nent && p + 46 <= zip.size(); ei++) {
        if (load_u32_le(&zip[p]) != 0x02014b50u) { return false; }
        uint16_t meth = load_u16_le(&zip[p + 10]);
        uint32_t csz  = load_u32_le(&zip[p + 20]);
        uint32_t usz  = load_u32_le(&zip[p + 24]);
        uint16_t nlen = load_u16_le(&zip[p + 28]);
        uint16_t elen = load_u16_le(&zip[p + 30]);
        uint16_t clen = load_u16_le(&zip[p + 32]);
        uint32_t loff = load_u32_le(&zip[p + 42]);
        std::string nm(reinterpret_cast<const char *>(&zip[p + 46]), nlen);
        p += 46u + nlen + elen + clen;
        if (nm != entry_name) { continue; }
        if (loff + 30u > zip.size() || load_u32_le(&zip[loff]) != 0x04034b50u) { return false; }
        size_t data_off = (size_t)loff + 30u + load_u16_le(&zip[loff + 26]) + load_u16_le(&zip[loff + 28]);
        if (data_off + csz > zip.size()) { return false; }
        std::vector<uint8_t> raw(usz);
        if (meth == 0) {
            std::memcpy(raw.data(), &zip[data_off], usz);
        } else if (meth == 8) {
#if defined(__APPLE__)
            void * dl = dlopen("libz.dylib", RTLD_LAZY);
#else
            void * dl = dlopen("libz.so.1", RTLD_LAZY);
#endif
            if (!dl) { return false; }
            using fn_init = int (*)(z_streamp, int, const char *, int);
            using fn_inf  = int (*)(z_streamp, int);
            using fn_end  = int (*)(z_streamp);
            auto p_init = reinterpret_cast<fn_init>(dlsym(dl, "inflateInit2_"));
            auto p_inf  = reinterpret_cast<fn_inf>(dlsym(dl, "inflate"));
            auto p_end  = reinterpret_cast<fn_end>(dlsym(dl, "inflateEnd"));
            if (!p_init || !p_inf || !p_end) { dlclose(dl); return false; }
            z_stream zs;
            std::memset(&zs, 0, sizeof(zs));
            zs.next_in = const_cast<Bytef *>(reinterpret_cast<const Bytef *>(&zip[data_off]));
            zs.avail_in = csz;
            zs.next_out = reinterpret_cast<Bytef *>(raw.data());
            zs.avail_out = usz;
            bool ok = (p_init(&zs, -MAX_WBITS, ZLIB_VERSION, (int)sizeof(z_stream)) == Z_OK);
            if (ok) { ok = (p_inf(&zs, Z_FINISH) == Z_STREAM_END); p_end(&zs); }
            dlclose(dl);
            if (!ok) { return false; }
        } else {
            return false;
        }
        if (raw.size() < 10 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0) { return false; }
        size_t pay_off = (raw[6] == 1) ? (10u + load_u16_le(&raw[8])) : (12u + load_u32_le(&raw[8]));
        if (pay_off > raw.size()) { return false; }
        npy_payload.assign(raw.begin() + (ptrdiff_t)pay_off, raw.end());
        return true;
    }
    return false;
}
#endif

static void test_vectors_dir(const std::string & vdir) {
    std::string e2e = vdir + "/e2e_256x512";
    st_file st;
    check(st.load(e2e + "/model.safetensors"), "load e2e model.safetensors");
    std::vector<uint8_t> exp_b, man_b, npz_b;
    check(read_file_bytes(e2e + "/e2e_expected.json", exp_b), "read e2e_expected.json");
    check(read_file_bytes(e2e + "/fitq_manifest.json", man_b), "read e2e fitq_manifest.json");
    check(read_file_bytes(e2e + "/e2e_reference.npz", npz_b), "read e2e_reference.npz");
    std::string exp_s(exp_b.begin(), exp_b.end()), man_s(man_b.begin(), man_b.end());

    /* Verify single & sharded container alignment on disk */
    st_file st_single;
    if (st_single.load(vdir + "/single/model.safetensors")) {
        check(ggml_fitq2_check_safetensors_alignment(st_single.hdr_len, (uint64_t)st_single.raw.size(), 0, 256, true),
              "vectors_v2/single 256B/16KiB alignment");
    }

#ifdef FITQ2_HAS_DL_ZLIB
    std::vector<uint8_t> xb, xqb, xscb, xbsb;
    check(load_npz_entry(npz_b, "X.npy", xb) && xb.size() == 4u * 512u * 4u, "npz X.npy");
    check(load_npz_entry(npz_b, "X_q.npy", xqb) && load_npz_entry(npz_b, "X_scale.npy", xscb) &&
          load_npz_entry(npz_b, "X_block_sum.npy", xbsb), "npz X_q/X_scale/X_block_sum");

    uint64_t sig_len = 0;
    const uint8_t * sig_in_p = st.span("L0.in.x.signs", sig_len, false);
    check(sig_in_p != nullptr && sig_len == 64u, "e2e L0.in.x.signs span");
    std::vector<uint32_t> sig_in(16);
    std::memcpy(sig_in.data(), sig_in_p, 64);

    const int M = 4, N = 256, K = 512, B_ROT = 128, NB = 4;
    std::vector<float> X((size_t)M * K), X_rot((size_t)M * K);
    std::memcpy(X.data(), xb.data(), xb.size());
    for (int ti = 0; ti < M; ti++) {
        std::vector<double> xd(K);
        for (int j = 0; j < K; j++) { xd[(size_t)j] = (double)X[(size_t)ti * K + j]; }
        ggml_fitq2_apply_signs_f64(xd.data(), K, sig_in.data());
        ggml_fitq2_fwht_f64(xd.data(), K, B_ROT);
        for (int j = 0; j < K; j++) { X_rot[(size_t)ti * K + j] = (float)xd[(size_t)j]; }
    }
    std::vector<int8_t> X_q((size_t)M * K);
    std::vector<float> X_sc((size_t)M * NB);
    std::vector<int32_t> X_bs((size_t)M * NB);
    check(ggml_fitq2_quantize_a8_block(X_rot.data(), M, K, 128, X_q.data(), X_sc.data(), X_bs.data()) == 0, "e2e quantize_a8");
    check(std::memcmp(X_q.data(), xqb.data(), xqb.size()) == 0, "e2e X_q bit-exact");
    check(std::memcmp(X_sc.data(), xscb.data(), xscb.size()) == 0, "e2e X_scale bit-exact");
    check(std::memcmp(X_bs.data(), xbsb.data(), xbsb.size()) == 0, "e2e X_block_sum bit-exact");

    const ggml_fitq2_code * codes = ggml_fitq2_codes();
    int e2e_dot_pass = 0, e2e_ya8_pass = 0;
    for (int ci = 0; ci < GGML_FITQ2_NUM_CODES; ci++) {
        const ggml_fitq2_code * c = &codes[ci];
        std::string tname = std::string("model.language_model.layers.0.proj_") + c->name + ".weight";
        size_t epos = exp_s.find("\"" + std::string(c->name) + "\"");
        std::string want_dot, want_ya8, want_yfp;
        check(epos != std::string::npos &&
              extract_json_string(exp_s, epos, "dot_u8_sha256", want_dot) &&
              extract_json_string(exp_s, epos, "y_a8_sha256", want_ya8) &&
              extract_json_string(exp_s, epos, "y_fp32_sha256", want_yfp), "parse e2e_expected code");
        size_t mpos = man_s.find("\"" + tname + "\":{");
        double unit_d = 0.0;
        check(mpos != std::string::npos && extract_json_double(man_s, mpos, "unit", unit_d), "parse manifest unit");

        uint64_t sl = 0, srl = 0, osl = 0;
        const uint8_t * sp  = st.span(tname + ".streams", sl, true);
        const uint8_t * srp = st.span(tname + ".s_row", srl, true);
        const uint8_t * osp = st.span(tname + ".out_signs", osl, false);
        check(sp && srp && osp && srl == (uint64_t)N * 4u && osl == 32u, "e2e tensor spans + 256B align");
        std::vector<uint32_t> streams(sl / 4u), out_sig(8);
        std::vector<float> s_row(N);
        std::memcpy(streams.data(), sp, (size_t)sl);
        std::memcpy(s_row.data(), srp, (size_t)srl);
        std::memcpy(out_sig.data(), osp, 32u);

        std::vector<int32_t> dot_u8((size_t)M * N * NB);
        check(ggml_fitq2_dot_packed_a8_blocks(c, streams.data(), X_q.data(), M, N, K, 128, dot_u8.data(), false) == 0, "e2e dot_u8");
        char got_dot[65];
        ggml_fitq2_sha256_hex(dot_u8.data(), dot_u8.size() * sizeof(int32_t), got_dot);
        bool dot_ok = (std::strcmp(got_dot, want_dot.c_str()) == 0);
        check(dot_ok, "e2e dot_u8_sha256 exact match");
        if (dot_ok) { e2e_dot_pass++; }

        if (c->centre >= 64.0f) {
            std::vector<int32_t> dot_s8((size_t)M * N * NB);
            check(ggml_fitq2_dot_packed_a8_blocks(c, streams.data(), X_q.data(), M, N, K, 128, dot_s8.data(), true) == 0, "e2e dot_s8");
            bool s8_ok = true;
            for (int ti = 0; ti < M; ti++) {
                for (int r = 0; r < N; r++) {
                    for (int b = 0; b < NB; b++) {
                        size_t idx = ((size_t)ti * N + r) * NB + b;
                        if (dot_s8[idx] != dot_u8[idx] - 128 * X_bs[(size_t)ti * NB + b]) { s8_ok = false; }
                    }
                }
            }
            check(s8_ok, "e2e signed_i8 dot_s8 identity");
        }

        std::vector<float> y_a8((size_t)M * N);
        check(ggml_fitq2_mul_mat_a8(c, streams.data(), s_row.data(), (float)unit_d, sig_in.data(), out_sig.data(),
                                    B_ROT, B_ROT, 128, X.data(), M, N, K, y_a8.data()) == 0, "e2e mul_mat_a8");
        std::vector<uint8_t> ya8_ref_b, yfp_ref_b;
        check(load_npz_entry(npz_b, std::string("y_a8__") + c->name + ".npy", ya8_ref_b) &&
              load_npz_entry(npz_b, std::string("y_fp32__") + c->name + ".npy", yfp_ref_b), "npz y_a8/y_fp32");
        char ref_ya8_sha[65], ref_yfp_sha[65];
        ggml_fitq2_sha256_hex(ya8_ref_b.data(), ya8_ref_b.size(), ref_ya8_sha);
        ggml_fitq2_sha256_hex(yfp_ref_b.data(), yfp_ref_b.size(), ref_yfp_sha);
        check(std::strcmp(ref_ya8_sha, want_ya8.c_str()) == 0 && std::strcmp(ref_yfp_sha, want_yfp.c_str()) == 0,
              "npz y_a8/y_fp32 sha256 matches e2e_expected.json");

        std::vector<float> ya8_ref((size_t)M * N), yfp_ref((size_t)M * N);
        std::memcpy(ya8_ref.data(), ya8_ref_b.data(), ya8_ref_b.size());
        std::memcpy(yfp_ref.data(), yfp_ref_b.data(), yfp_ref_b.size());
        double mg = 0.0;
        bool rok = rowwise_ok(y_a8.data(), ya8_ref.data(), M, N, &mg);
        check(rok, "e2e y_a8 rowwise_ok margin <= 1.0");
        if (rok) { e2e_ya8_pass++; }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < y_a8.size(); i++) {
            double d = (double)y_a8[i] - (double)yfp_ref[i];
            num += d * d; den += (double)yfp_ref[i] * (double)yfp_ref[i];
        }
        check(std::sqrt(num) / std::fmax(1e-12, std::sqrt(den)) < 0.05, "e2e y_a8 vs y_fp32 rel_err < 0.05");
    }
    std::printf("E2E 256x512 PASS: dot_u8_sha256=%d/15, y_a8_rowwise_ok=%d/15\n", e2e_dot_pass, e2e_ya8_pass);
#else
    std::printf("SKIP npz inflate (no POSIX dlopen+zlib.h)\n");
#endif
}

static void run_bench(void) {
    const int N = 4096, K = 4096, ITERS = 10;
    const char * names[4] = { "fq0p5", "fq2", "fq4", "fq6" };
    std::vector<float> x(K, 0.25f), s_row(N, 0.1f), y(N, 0.0f);
    std::vector<uint32_t> sig_in(K / 32, 0xA55A3C19u), out_sig(N / 32, 0x69C3A51Eu);
    for (int i = 0; i < K; i++) { x[(size_t)i] = std::sin((float)i * 0.17f); }
    for (const char * nm : names) {
        const ggml_fitq2_code * c = ggml_fitq2_code_by_name(nm);
        size_t nwords = (size_t)(N / 16) * (size_t)(K / 16) * (size_t)c->W;
        std::vector<uint32_t> streams(nwords, 0x3C5A96A5u);
        float u = ggml_fitq2_code_default_unit(c);
        ggml_fitq2_mul_mat_a8(c, streams.data(), s_row.data(), u, sig_in.data(), out_sig.data(), 128, 128, 128, x.data(), 1, N, K, y.data());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; it++) {
            ggml_fitq2_mul_mat_a8(c, streams.data(), s_row.data(), u, sig_in.data(), out_sig.data(), 128, 128, 128, x.data(), 1, N, K, y.data());
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)ITERS;
        double bytes = (double)(nwords * sizeof(uint32_t));
        double gbps  = (bytes / 1e9) / (us / 1e6);
        std::printf("BENCH 4096x4096 %-6s: %8.1f us/call | %6.2f GB/s (%.2f MiB streams, y0=%.4f)\n",
                    nm, us, gbps, bytes / (1024.0 * 1024.0), y[0]);
    }
}

int main(int argc, char ** argv) {
    std::string vdir;
    bool do_bench = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--vectors-dir") == 0 && i + 1 < argc) {
            vdir = argv[++i];
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        }
    }
    test_sha_and_spec_basics();
    test_19_golden_rings();
    test_a8_and_fwht_and_matmul();
    if (!vdir.empty()) {
        test_vectors_dir(vdir);
    }
    if (do_bench) {
        run_bench();
    }
    std::printf("FITQ 2.0 conformance: %d/%d checks passed (%d failed)\n", g_checks - g_fails, g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
