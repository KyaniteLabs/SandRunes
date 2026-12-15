#pragma once

// ============================================================================
// Shared Self-Contained FIPS 180-4 SHA-256 Helper (Zero External Crypto Deps)
// ============================================================================
// Pure C++17 header-only implementation shared by Kyanite Engram v2 (.keng)
// and SandRunes MiniCPM5 .kloop v3 (KLOP v3 + PSP3). Safe under UNITY_BUILD.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace kyanite {
namespace sha256 {

class Sha256 {
public:
    Sha256() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
    }

    void update(const uint8_t * data, size_t len) {
        if (len == 0u || data == nullptr) {
            return;
        }
        total_bytes_ += static_cast<uint64_t>(len);
        size_t off = 0u;

        if (buf_len_ > 0u) {
            const size_t take = std::min(len, static_cast<size_t>(64u - buf_len_));
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64u) {
                process_block(buf_);
                buf_len_ = 0u;
            }
        }

        while (off + 64u <= len) {
            process_block(data + off);
            off += 64u;
        }

        if (off < len) {
            const size_t rem = len - off;
            std::memcpy(buf_, data + off, rem);
            buf_len_ = rem;
        }
    }

    std::array<uint8_t, 32> finalize() {
        uint8_t tail[128] = {};
        if (buf_len_ > 0u) {
            std::memcpy(tail, buf_, buf_len_);
        }
        tail[buf_len_] = 0x80u;
        const size_t padded_len = (buf_len_ < 56u) ? 64u : 128u;
        const uint64_t bit_len = total_bytes_ * 8u;
        for (int i = 0; i < 8; ++i) {
            tail[padded_len - 1u - static_cast<size_t>(i)] =
                static_cast<uint8_t>((bit_len >> (8u * static_cast<unsigned>(i))) & 0xFFu);
        }
        process_block(tail);
        if (padded_len == 128u) {
            process_block(tail + 64u);
        }

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i) * 4u + 0u] = static_cast<uint8_t>((state_[i] >> 24u) & 0xFFu);
            out[static_cast<size_t>(i) * 4u + 1u] = static_cast<uint8_t>((state_[i] >> 16u) & 0xFFu);
            out[static_cast<size_t>(i) * 4u + 2u] = static_cast<uint8_t>((state_[i] >> 8u) & 0xFFu);
            out[static_cast<size_t>(i) * 4u + 3u] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void process_block(const uint8_t * blk) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const size_t idx = static_cast<size_t>(i) * 4u;
            w[i] = (static_cast<uint32_t>(blk[idx]) << 24u) |
                   (static_cast<uint32_t>(blk[idx + 1u]) << 16u) |
                   (static_cast<uint32_t>(blk[idx + 2u]) << 8u) |
                   static_cast<uint32_t>(blk[idx + 3u]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1    = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0    = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8]    = {};
    uint8_t  buf_[64]     = {};
    size_t   buf_len_     = 0u;
    uint64_t total_bytes_ = 0u;
};

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t * data, size_t len) {
    Sha256 hasher;
    if (data != nullptr && len > 0u) {
        hasher.update(data, len);
    }
    return hasher.finalize();
}

inline std::string sha256_hex(const std::array<uint8_t, 32> & digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        out[2u * i]      = kHex[(digest[i] >> 4u) & 0xFu];
        out[2u * i + 1u] = kHex[digest[i] & 0xFu];
    }
    return out;
}

} // namespace sha256
} // namespace kyanite
