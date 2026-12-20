#!/usr/bin/env python3
"""
SP-01 verifier: adaptive confidence-gated draft length controller.

Layers:
  1. Source-bound structural checks: the controller lives in common/speculative-policy.h,
     is wired opt-in behind params.adaptive in common/speculative.cpp (draft-simple and
     ngram-* only, static n_max expressions preserved on the flag-off branch), and the
     flags exist in common/arg.cpp + common/common.h and are documented.
  2. A Python reference model that mirrors the C++ controller exactly (integer ceil).
  3. Deterministic policy cases: empty window, partial window, 0 accepted, all accepted,
     monotonicity, clamping, window eviction, zero-drafted rounds, window bounds, the
     n_min floor rule, and the early-abort trigger of common_speculative_confidence_tracker.
  4. Differential testing against the real C++ header (compiled with c++ when available):
     seeded random push sequences and tracker runs must produce identical results.

Exits 0 only when every check passes. ASCII-only.
"""

from __future__ import annotations

import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

POLICY_H = "common/speculative-policy.h"
SPEC_CPP = "common/speculative.cpp"
COMMON_H = "common/common.h"
ARG_CPP = "common/arg.cpp"
DOC_MD = "docs/speculative.md"

WINDOW_MIN = 1
WINDOW_MAX = 256

FAILURES: list[str] = []


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def fail(msg: str) -> None:
    FAILURES.append(msg)
    print(f"[FAIL] {msg}")


def read_rel(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def check(cond: bool, msg: str) -> None:
    ok(msg) if cond else fail(msg)


# ---------------------------------------------------------------------------------------
# Python reference model (mirrors common_speculative_adaptive_nmax)
# ---------------------------------------------------------------------------------------

def clamp_window(w: int) -> int:
    return max(WINDOW_MIN, min(WINDOW_MAX, w))


class AdaptiveNMax:
    def __init__(self, window: int = 16) -> None:
        self.window = clamp_window(window)
        self.reset()

    def reset(self) -> None:
        self.hist: list[tuple[int, int]] = []
        self.sum_acc = 0
        self.sum_drf = 0

    def empty(self) -> bool:
        return not self.hist

    def full(self) -> bool:
        return len(self.hist) == self.window

    def push(self, n_accepted: int, n_drafted: int) -> None:
        if n_drafted <= 0:
            return
        a = max(n_accepted, 0)
        if self.full():
            oa, od = self.hist.pop(0)
            self.sum_acc -= oa
            self.sum_drf -= od
        self.hist.append((a, n_drafted))
        self.sum_acc += a
        self.sum_drf += n_drafted

    def ratio(self) -> float:
        if self.sum_drf <= 0:
            return 0.0
        r = self.sum_acc / self.sum_drf
        return 1.0 if r > 1.0 else r

    def n_max_effective(self, cap: int, floor: int) -> int:
        cap = max(cap, 0)
        floor = max(floor, 0)
        floor = min(floor, cap)
        if not self.hist or self.sum_drf <= 0 or cap == floor:
            return cap
        span = cap - floor
        n = floor + (self.sum_acc * span + self.sum_drf - 1) // self.sum_drf
        return min(max(n, floor), cap)


class ConfidenceTracker:
    """Mirror of common_speculative_confidence_tracker (n_accepted is what the impls read)."""

    def __init__(self, p_min: float, p_cum_min: float) -> None:
        self.p_min = p_min if (math.isfinite(p_min) and p_min > 0.0) else 0.0
        self.p_cum_min = p_cum_min if (math.isfinite(p_cum_min) and p_cum_min > 0.0) else 0.0
        self.p_cum = 1.0
        self.n_accepted = 0

    def enabled(self) -> bool:
        return self.p_min > 0.0 or self.p_cum_min > 0.0

    def step(self, p_top1: float) -> bool:
        if not self.enabled():
            self.n_accepted += 1
            return True
        if not math.isfinite(p_top1) or p_top1 < 0.0:
            return False
        if self.p_min > 0.0 and p_top1 < self.p_min:
            return False
        if self.p_cum_min > 0.0:
            nxt = self.p_cum * min(1.0, p_top1)
            if nxt < self.p_cum_min:
                return False
            self.p_cum = nxt
        self.n_accepted += 1
        return True


# ---------------------------------------------------------------------------------------
# Layer 1: structural checks
# ---------------------------------------------------------------------------------------

def check_structure() -> None:
    policy = read_rel(POLICY_H)
    spec = read_rel(SPEC_CPP)
    common = read_rel(COMMON_H)
    arg = read_rel(ARG_CPP)
    doc = read_rel(DOC_MD)

    check("struct common_speculative_adaptive_nmax" in policy, "policy header defines common_speculative_adaptive_nmax")
    check("WINDOW_MAX = 256" in policy and "WINDOW_MIN = 1" in policy, "controller window bounds are 1..256")
    check("int32_t n_max_effective(int32_t cap, int32_t floor) const" in policy, "controller exposes n_max_effective(cap, floor)")
    check("void push(int32_t n_accepted, int32_t n_drafted)" in policy, "controller records (n_accepted, n_drafted) per round")
    check(re.search(r"bool\s+adaptive\s*=\s*false;", common) is not None, "common_params_speculative.adaptive defaults to false")
    check(re.search(r"int32_t\s+adaptive_window\s*=\s*16;", common) is not None, "common_params_speculative.adaptive_window defaults to 16")

    check('"--spec-draft-adapt"' in arg and "params.speculative.adaptive = value;" in arg, "--spec-draft-adapt flag is registered")
    check('"--spec-draft-adapt-window"' in arg and "value < 1 || value > 256" in arg, "--spec-draft-adapt-window is registered with the 1..256 range")
    check("--spec-draft-adapt" in doc, "docs/speculative.md documents --spec-draft-adapt")

    check("if (params_eff.adaptive) {" in spec and "impl->adaptive_init(params_eff.adaptive_window);" in spec,
          "controller is initialized only when params.adaptive is set")
    check("impl->adaptive_reset(seq_id);" in spec, "controller state resets at the beginning of a new generation")

    # draft-simple: the static expression survives verbatim on the flag-off branch
    check("const int32_t n_max_seq = adaptive ? n_max_round[seq_id] : params.n_max;" in spec,
          "draft-simple uses the controller cap only when adaptive")
    check("if ((n_max_seq <= (int) result.size()) ||" in spec, "draft-simple per-round cap is gated by the controller value")
    check(spec.count("adaptive_push(seq_id, n_accepted);") == 6, "six drafters (draft-simple + 5 ngram-*) feed verdicts back to the controller")
    check(spec.count("adaptive_clip(seq_id, *dp.result,") == 4, "four lookup drafters clip their draft to the controller cap")
    check("adaptive ? adaptive_n_max(seq_id, params.n_max, std::max(1, params.n_min)) : params.n_max" in spec,
          "ngram-mod keeps n_min as the controller floor and the static n_max otherwise")
    check(spec.count("(params.n_max <= (int) result.size()) ||") == 2, "untouched drafters (eagle3, mtp) keep their static n_max cap")

    # adapted impls must be the ones the SP-01 brief scopes
    for name in ("draft_simple", "ngram_simple", "ngram_suffix", "ngram_map_k", "ngram_mod", "ngram_cache"):
        start = spec.index(f"struct common_speculative_impl_{name} ")
        nxt = spec.find("\nstruct common_speculative_impl_", start + 1)
        seg = spec[start: nxt if nxt > 0 else len(spec)]
        check("adaptive" in seg, f"{name} is wired to the controller")
    for name in ("draft_eagle3", "draft_mtp"):
        start = spec.index(f"struct common_speculative_impl_{name} ")
        nxt = spec.find("\nstruct common_speculative_impl_", start + 1)
        seg = spec[start: nxt if nxt > 0 else len(spec)]
        check("adaptive" not in seg, f"{name} is left untouched (out of SP-01 scope)")


# ---------------------------------------------------------------------------------------
# Layer 3: deterministic policy cases (model)
# ---------------------------------------------------------------------------------------

def check_policy() -> None:
    cap, floor = 16, 1

    c = AdaptiveNMax(16)
    check(c.n_max_effective(cap, floor) == cap, "empty window starts at the configured n_max")
    check(c.empty() and not c.full(), "empty window reports empty and not full")

    # window not full: ratio is over the samples seen so far
    c = AdaptiveNMax(4)
    c.push(8, 8)
    check(not c.empty() and not c.full() and c.n_max_effective(cap, floor) == cap, "partial window with all accepted stays at cap")
    c.push(0, 8)
    # sums 8/16 -> ceil(0.5 * 15) = 8 -> 1 + 8 = 9
    check(c.n_max_effective(cap, floor) == 9, "partial window mixes accepted/drafted over the samples seen")

    # 0 accepted
    c = AdaptiveNMax(16)
    for _ in range(16):
        c.push(0, 8)
    check(c.full() and c.n_max_effective(cap, floor) == floor, "all-rejected full window collapses to the floor")
    check(c.n_max_effective(64, 48) == 48, "floor above 1 (ngram-mod n_min) is respected when nothing is accepted")

    # all accepted
    c = AdaptiveNMax(16)
    for _ in range(16):
        c.push(8, 8)
    check(c.n_max_effective(cap, floor) == cap and c.ratio() == 1.0, "all-accepted window stays at cap with ratio 1.0")

    # monotonicity: more accepted tokens in a round never lower the cap
    c0 = AdaptiveNMax(8)
    prev = -1
    mono = True
    for a in range(0, 17):
        c0.push(a, 16)
        e = c0.n_max_effective(cap, floor)
        if e < prev:
            mono = False
        prev = e
    check(mono, "effective cap is monotone in the accepted count of a round")

    # monotonicity across windows: a run of better rounds never lowers the cap
    cb = AdaptiveNMax(4)
    prev = -1
    mono = True
    for a in [0, 1, 2, 3, 4, 6, 8, 12, 16, 16, 16]:
        cb.push(a, 16)
        e = cb.n_max_effective(32, 1)
        if e < prev:
            mono = False
        prev = e
    check(mono, "effective cap recovers monotonically as rounds improve")

    # clamping
    c = AdaptiveNMax(4)
    c.push(0, 8)
    check(c.n_max_effective(16, 1) == 1 and c.n_max_effective(0, 1) == 0, "cap 0 yields 0 regardless of the floor")
    check(c.n_max_effective(5, 9) == 5, "floor above cap is clamped to cap")
    check(c.n_max_effective(-3, -2) == 0, "negative cap and floor clamp to 0")
    check(c.n_max_effective(16, -7) == 0, "negative floor clamps to 0 (ceil of a zero ratio is 0)")
    c.push(100, 8)  # accepted > drafted cannot happen in practice; must not exceed cap
    check(c.n_max_effective(16, 1) == 16 and c.ratio() == 1.0, "ratio above 1 is clamped and the cap is never exceeded")

    # window eviction: the oldest round is dropped once the window is full
    c = AdaptiveNMax(2)
    c.push(8, 8)
    c.push(0, 8)
    check(c.n_max_effective(cap, floor) == 9, "two rounds 8/8 and 0/8 give the half-ratio cap")
    c.push(8, 8)
    check(c.sum_acc == 8 and c.sum_drf == 16 and c.n_max_effective(cap, floor) == 9, "third round evicts the oldest (8/8), keeping 0/8 + 8/8")

    # zero-drafted rounds carry no information and do not consume a slot
    c = AdaptiveNMax(2)
    c.push(0, 0)
    c.push(3, 0)
    check(c.empty() and c.n_max_effective(cap, floor) == cap, "zero-drafted rounds are ignored")
    c.push(0, 4)
    c.push(0, 0)
    check(not c.full(), "zero-drafted round does not fill the window")

    # window bounds
    check(AdaptiveNMax(0).window == 1 and AdaptiveNMax(-5).window == 1, "window below 1 clamps to 1")
    check(AdaptiveNMax(999).window == 256 and AdaptiveNMax(256).window == 256, "window above 256 clamps to 256")
    c = AdaptiveNMax(1)
    c.push(0, 4)
    check(c.full() and c.n_max_effective(16, 1) == 1, "window of 1 tracks only the last round")

    # n_min floor rule used by the impls: the cap never drops below n_min (or above n_max)
    for n_max, n_min in [(16, 0), (16, 4), (64, 48), (8, 12)]:
        c = AdaptiveNMax(4)
        worst = min(n_max, 10**6)
        for a in (0, 1, 3, 7):
            c.push(a, 8)
            e = c.n_max_effective(n_max, max(1, n_min))
            worst = min(worst, e)
        check(worst >= min(n_max, max(1, n_min)) and worst <= n_max, f"cap stays within [max(1, n_min), n_max] for n_max={n_max}, n_min={n_min}")

    # early abort: the p-min / p-cum tracker stops the round at the first low-confidence token
    t = ConfidenceTracker(0.5, 0.0)
    steps = [0.9, 0.4, 0.9]
    kept = 0
    for p in steps:
        if not t.step(p):
            break
        kept += 1
    check(kept == 1 and t.n_accepted == 1, "p_min tracker aborts the round at the first token below the threshold")

    t = ConfidenceTracker(0.0, 0.5)
    kept = 0
    for p in [0.8, 0.8, 0.8, 0.8]:
        if not t.step(p):
            break
        kept += 1
    check(kept == 3 and t.n_accepted == 3, "p_cum_min tracker aborts once the running product falls below the threshold")

    t = ConfidenceTracker(0.0, 0.0)
    check(all(t.step(0.001) for _ in range(64)) and t.n_accepted == 64, "disabled tracker never aborts (legacy behavior)")
    t = ConfidenceTracker(0.5, 0.0)
    check(not t.step(float("nan")) and not t.step(-0.1) and t.n_accepted == 0, "non-finite or negative confidence aborts the round")

    # composition: abort first, then cap - the round length is min(cap, tracker prefix)
    c = AdaptiveNMax(4)
    for _ in range(4):
        c.push(0, 8)
    cap_now = c.n_max_effective(16, 1)
    t = ConfidenceTracker(0.5, 0.0)
    probs = [0.9, 0.9, 0.2, 0.9, 0.9]
    prefix = 0
    for p in probs:
        if not t.step(p):
            break
        prefix += 1
    check(min(cap_now, prefix) == 1, "controller cap and tracker prefix compose to the round length")


# ---------------------------------------------------------------------------------------
# Layer 4: differential testing against the real C++ header
# ---------------------------------------------------------------------------------------

HARNESS = r"""
#include "speculative-policy.h"
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string kind;
        ss >> kind;
        if (kind == "A") {
            int window, cap, fl;
            if (!(ss >> window >> cap >> fl)) { continue; }
            common_speculative_adaptive_nmax ctl(window);
            std::printf("%d", ctl.n_max_effective(cap, fl));
            int a, d;
            while (ss >> a >> d) {
                ctl.push(a, d);
                std::printf(" %d %.9g %zu %lld %lld", ctl.n_max_effective(cap, fl), (double) ctl.ratio(),
                            ctl.samples(), (long long) ctl.sum_accepted(), (long long) ctl.sum_drafted());
            }
            std::printf("\n");
        } else if (kind == "T") {
            float pmin, pcum, p;
            if (!(ss >> pmin >> pcum)) { continue; }
            common_speculative_confidence_tracker tr(pmin, pcum);
            std::printf("%d", (int) tr.enabled());
            while (ss >> p) {
                std::printf(" %d", (int) tr.step(p));
            }
            std::printf(" %d\n", tr.n_accepted);
        }
    }
    return 0;
}
"""


def compile_harness(workdir: Path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return None
    src = workdir / "sp01_harness.cpp"
    src.write_text(HARNESS, encoding="utf-8")
    exe = workdir / "sp01_harness"
    res = subprocess.run([cxx, "-std=c++17", "-O0", "-I", str(REPO / "common"), str(src), "-o", str(exe)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        fail(f"harness compile failed:\n{res.stderr.strip()}")
        return None
    return exe


def check_differential() -> None:
    rng = random.Random(0x5A01)
    lines: list[str] = []
    models: list[tuple[AdaptiveNMax, int, int]] = []
    for _ in range(300):
        window = rng.randint(-2, 70)
        cap = rng.randint(-2, 64)
        floor = rng.randint(-2, 70)
        n_push = rng.randint(0, 40)
        m = AdaptiveNMax(window)
        parts = [f"A {window} {cap} {floor}"]
        exp = [str(m.n_max_effective(cap, floor))]
        for _ in range(n_push):
            a = rng.randint(-1, 40)
            d = rng.randint(-1, 40)
            parts.append(f"{a} {d}")
            m.push(a, d)
            exp.append("%d %.9g %d %d %d" % (m.n_max_effective(cap, floor), m.ratio(), len(m.hist), m.sum_acc, m.sum_drf))
        lines.append(" ".join(parts))
        models.append((m, cap, floor, exp))  # type: ignore[var-annotated]

    tracker_lines: list[str] = []
    tracker_exp: list[str] = []
    for _ in range(200):
        pmin = rng.choice([0.0, 0.25, 0.5, 0.75, 0.9])
        pcum = rng.choice([0.0, 0.3, 0.5, 0.9])
        probs = [round(rng.random(), 3) for _ in range(rng.randint(0, 24))]
        t = ConfidenceTracker(pmin, pcum)
        outs = [str(int(t.enabled()))]
        for p in probs:
            outs.append(str(int(t.step(p))))
        outs.append(str(t.n_accepted))
        tracker_lines.append("T " + " ".join("%g" % x for x in [pmin, pcum] + probs))
        tracker_exp.append(" ".join(outs))

    with tempfile.TemporaryDirectory(prefix="sp01-") as tmp:
        exe = compile_harness(Path(tmp))
        if exe is None:
            print("[SKIP] C++ differential (no C++ compiler or harness failed to build)")
            return
        res = subprocess.run([str(exe)], input="\n".join(lines + tracker_lines) + "\n",
                             capture_output=True, text=True)
        if res.returncode != 0:
            fail(f"harness run failed:\n{res.stderr.strip()}")
            return
        out = res.stdout.strip().split("\n")
        if len(out) != len(lines) + len(tracker_lines):
            fail(f"harness produced {len(out)} lines, expected {len(lines) + len(tracker_lines)}")
            return

        n_bad = 0
        for (m, cap, floor, exp), got in zip(models, out[: len(lines)]):
            g = got.split()
            # token layout: initial cap, then 5 tokens per push (eff ratio samples acc drf)
            if len(g) != 1 + 5 * (len(exp) - 1):
                n_bad += 1
                continue
            bad = g[0] != exp[0]
            for i in range(1, len(exp)):
                e = exp[i].split()
                gt = g[1 + 5 * (i - 1): 6 + 5 * (i - 1)]
                if gt[0] != e[0] or gt[2] != e[2] or gt[3] != e[3] or gt[4] != e[4] \
                        or abs(float(gt[1]) - float(e[1])) > 1e-6:
                    bad = True
                    break
            if bad:
                n_bad += 1
        check(n_bad == 0, f"C++ controller matches the reference model on {len(lines)} seeded sequences ({n_bad} mismatches)")

        n_bad_t = 0
        for e, g in zip(tracker_exp, out[len(lines):]):
            if e.split() != g.split():
                n_bad_t += 1
        check(n_bad_t == 0, f"C++ confidence tracker matches the reference model on {len(tracker_lines)} seeded runs ({n_bad_t} mismatches)")


def main() -> int:
    check_structure()
    check_policy()
    check_differential()
    print()
    if FAILURES:
        print(f"verify_sp01_adaptive_draft.py: {len(FAILURES)} FAILURE(S)")
        return 1
    print("verify_sp01_adaptive_draft.py: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
