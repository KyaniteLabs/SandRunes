# Smol Training Playbook — Analysis & KyaniteLabs / SandRunes Adaptations

- **Primary source:** Hugging Face TB, *The Smol Training Playbook: The Secrets to Building World-Class LLMs* (`https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook`, `app/src/content/article.mdx`, 5,807 lines / ~67,321 words)
- **Archived verbatim raw copy:** `g2:/home/simon/wiki/raw/articles/huggingface-smol-training-playbook-2025.mdx` (+ benchmark JSONs in `g2:/home/simon/wiki/raw/assets/smol-training-playbook/`)
- **Ingested:** 2026-12-22
- **Cross-agent skill:** `smol-training-playbook` (installed across MBA and `g2` agent skill roots)
- **Wiki pages:** `concepts/smol-training-playbook-pretraining-and-architecture.md`, `concepts/smol-training-playbook-posttraining-and-adaptations.md`

---

## 1. Executive Synthesis

*The Smol Training Playbook* documents Hugging Face's end-to-end engineering behind SmolLM3 (3B dense, 11T tokens, GQA, NoPE every 4th layer, tied embeddings, 128k context via ABF RoPE + YaRN, dual-mode `/think` + `/no_think` post-training). Its central operational thesis is **derisking**: every architectural, optimizer, data, and post-training choice must earn its place on a cheap matched proxy ablation before touching a multi-hour cluster budget, and final bugs often live in *glue* (dataloaders, shuffling, TP RNG seeds, chat templates) rather than equations.

### Key Empirical Findings Worth Preserving
1. **Architecture (`L694-2054`):**
   - **GQA (4 KV groups)** matched MHA quality at 3B / 100B tokens with much lower KV cache memory.
   - **Tied input/output embeddings** matched a parameter-matched untied model across benchmarks (except WinoGrande) while avoiding ~18% embedding bloat at 1.2B (`L1005-1046`). Note: this matters strongly for 128k-248k vocab small models and speculative drafters.
   - **RNoPE ("NoPE" every 4th layer)** matched full RoPE on short contexts and improved long-context generalization; sliding-window attention (4k/8k/16k) lost to full attention on RULER during 4k->32k extension (`L1182`, `L2012`, `L2996`).
   - **Intra-document attention masking** was neutral on short context (tiny PIQA gain) and essential for long-context training stability (`L937-985`).
   - **Stability:** Removing weight decay from embeddings (OLMo 2 trick) reduced embedding norm drift with no loss penalty (`L1340-1345`). Z-loss (`lambda * log^2(Z)`) was quality-neutral and prevents softmax logit explosions; SmolLM3 skipped it only due to an unoptimized kernel (`L1292-1300`). `QK-norm` bounds attention logits before softmax (`L1384-1386`).
   - **Depth vs width at 3B:** Qwen2.5-3B (deeper) matched Llama-3.2-3B and Falcon3-H1-3B on loss while favoring compositional generalization (`L2014`).
   - **Tokenizer selection:** Measure domain/language fertility on target workloads rather than copying another model's 256k vocab (`L2039`).
2. **Optimizer, WSD Schedule, & Curricula (`L2055-2607`):**
   - **AdamW defaults** remain remarkably stable: `beta1=0.9, beta2=0.95`, `grad_clip=1.0`, `weight_decay=0.1` (`0.01` for large Llama 3 / smaller fine-tuning). New optimizers (e.g., Muon) need matched hyperparameter sweeps to compare fairly against a well-tuned AdamW (`L2085-2106`).
   - **WSD (Warmup-Stable-Decay)** matches cosine decay with a **10-20% cooldown window** (`SmolLM3` used 10%) while allowing mid-run extension, early decay probes, and multi-horizon checkpoint branching without fixing the final step count upfront (`L2182-2264`).
   - **Three-stage curriculum (`L2957-2961`):** Stage 1 (8T, 4k base: 75% web [50/50 or 60/40 FineWeb-Edu/DCLM], 12% multilingual, 10% code, 3% math) -> Stage 2 (2T high-quality injection: Stack-Edu, FineMath4+, MegaMath, Q&A) -> Stage 3 (1.1T LR decay: upsampled code/math + OpenMathReasoning/OpenCodeReasoning/OpenMathInstruct). New candidate datasets are tested via cheap 50B-token **40% baseline / 60% candidate** annealing ablations (`L2597-2602`).
3. **The Four Scaling Mysteries (`L2648-2855`):**
   - **#1 Vanishing throughput:** Shared FSx/Weka cache evictions across 24 TB -> staged shards onto local NVMe RAID (`26.59 GiB/s`, `6.3x` faster than network storage) plus a preloaded spare node (`L2683-2702`, `L5211`).
   - **#2 Periodic throughput drops:** `nanosets` dataloader built an ever-growing global index consuming shared memory as step count rose from 32k to 3.2M -> swapped to Megatron-derived `TokenizedBytes` (`L2732-2770`).
   - **#3 Noisy loss spikes:** Sequential reads inside long code files filled entire batches with one low-quality file -> offline sequence-level pre-shuffling with per-epoch seeds (`L2774-2789`).
   - **#4 Underperforming 3B vs 1.7B:** Identical RNG seeds across `TP=2` ranks destroyed tensor-parallel weight diversity; isolated only by comparing against a matched `1.7B` non-TP canary (`set_random_seed(seed + tp_rank)`, `L2806-2851`).
4. **Long-Context Extension (`L2963-3005`):**
   - Sequential ABF RoPE scaling: `4k -> 32k (theta=2M) -> 64k (theta=5M)` with **RULER** (not noisy HELMET) for base-model evals, then **YaRN** extrapolation to `128k` (starting from 64k outperformed 32k).
5. **Post-Training: SFT, Chat Templates, APO-zero, RLVR, & On-Policy KD (`L3026-4254`):**
   - **The "vampire technologist" chat-template bug (`L3523-3554`):** Passing `custom_instructions=None` silently replaced persona instructions with SmolLM3's default system prompt while leaving the vampire assistant trace intact. Rule: *always vibe-test rendered prompts and completions, even when aggregate evals look green.*
   - **Multi-turn reasoning switch (`IFThink` / `ThinkFollow`, `L3560-3624`):** Single-turn reasoning SFT fails multi-turn `/think` vs `/no_think` switching; synthetic multi-turn mixed exchanges fix it.
   - **SFT LR sweeps (`L3750-3775`):** Post-training runs are cheap enough to sweep `[1e-6, 3e-6, 1e-5, 3e-5, 1e-4]`; individual reasoning benchmarks (AIME25) collapse steeply above `1e-5`.
   - **Preference optimization (`APO-zero`, `L3938-4022`):** `APO-zero` anchors chosen vs rejected likelihood shifts (beating plain DPO on both IFEval `+15-20 pp` and out-of-domain reasoning). Hyperparameters: LR `5x-20x` below SFT LR (`1e-6` for `/think` stability), `beta` in `[0.1, 0.5]`, 1 epoch per partition before overfitting.
   - **RLVR / GRPO reward hacking (`L4072-4148`):** Applying GRPO to `/no_think` turned it into `/think` (long CoT with "Wait, ...")! Fix: **DAPO overlong completion soft penalty** (`L_max`, `L_cache`, linear ramp `0 -> -1`, tuned `2.5k-3k`). Jointly RL-training both modes remained unstable (why Qwen3 ships separate Instruct and Thinking checkpoints).
   - **On-Policy Distillation (`L4172-4218`):** In Qwen3's reported results, on-policy KD beat off-policy KD *and* RLVR (`74.4` vs `67.6` vs `55.0` AIME24; `60.3` vs `52.9` vs `42.0` LiveCodeBench v5) at **~1/10th the GPU hours** (`1,800` vs `17,920`), and Thinking Machines showed it cures **catastrophic forgetting** after domain fine-tuning. For mismatched tokenizers, HF introduces **GOLD** (General On-Policy Logit Distillation).
   - **Semi-online DPO (`L4219-4237`):** Even `s=100`-step semi-online DPO matched online DPO and GRPO on Math500 (`58.9` vs `58.7` vs `58.1`).

---

## 2. KyaniteLabs / SandRunes Adaptable Techniques Action Matrix

| # | Playbook Technique | Exact Local Pain Point It Fixes | Concrete SandRunes / Kyanite Adaptation | Status |
|---|---|---|---|---|
| 1 | **On-policy KD (`on_policy_kd`, Qwen3 + Thinking Machines + GOLD)** | Pure off-policy teacher CE/KL leaves exposure bias and degrades non-target behavior after healing/QAD | Sample 1 student rollout per prompt and grade with teacher top-k logits during **LFM3 Pocket QAD** (Kaggle) and **Qwen4 / Cascade-3 healing** (Higgsfield). Cheaper than GRPO and directly reverses catastrophic forgetting. | Wired in `tools/sandrune/distill_recipes.py` (`--on-policy-ratio`) |
| 2 | **Dual-mode `/think` + `/no_think` calibration mix + `IFThink` turns** | Lane B1/B2 healing improved `<think>` closing (`2x` Grug exact) but drifted WikiText-2 PPL (`7.32 -> 9.69` / `10.69 -> 11.15`) | Pair every Vault v5 `<think>` healing batch with anchored `/no_think` general/prose traces (e.g., `think_mix_ratio=0.85` or `0.15` anchor sweep) plus multi-turn `/think` <-> `/no_think` transitions. | Wired in `tools/sandrune/distill_recipes.py` (`--think-mix-ratio`) |
| 3 | **`APO-zero` + DAPO overlong `<think>` soft penalty** | Cascade iPad loop-to-death and `4/36` `think_truncated_no_code` misses; plain DPO lets both chosen & rejected log-probs fall | Run a short 1-epoch `APO-zero` pass (`LR = SFT/10`, `beta in [0.1, 0.5]`) on strong-vs-terse `<think>` pairs and apply DAPO soft length penalty (`L_max`, `L_cache`) to prevent runaway thinking loops. | Wired in `tools/sandrune/distill_recipes.py` (`--preference-loss apo_zero`) |
| 4 | **WSD schedule (`1-sqrt`, 15% cooldown decay)** | Hard credit caps on Higgsfield (`120 cr`) & Kaggle timeouts interrupted cosine runs mid-slope | Default new training/drafter runs to WSD (`5%` warmup, `80%` stable, `15%` branchable cooldown decay) so any intermediate checkpoint can trigger a clean final decay into a deployable model. | Wired in `tools/sandrune/distill_recipes.py` (`--lr-schedule wsd_1sqrt`) |
| 5 | **Tied embeddings + RNoPE + intra-doc masking** | `201k-248k` vocab drafters (`Inkling-2`, `Qwen4`) bloat param/VRAM footprint and drift past 4k context | Use tied input/output embeddings on sub-2B LFM3 pocket specialists & small drafters (saves ~13-18% params), apply RNoPE on every 4th draft layer where supported, and enforce intra-document attention masks during packed training. | Design spec for `drafter_train.py` & LFM3 v2 |
| 6 | **Z-loss (`1e-4`) + no embedding weight decay + `QK-norm`** | Low-bit (`IQ2_XS`/`Q2_K`) quantized-spine LoRA healing risks FP16/BF16 logit spikes | Default `exclude_embed_weight_decay=True` and expose opt-in `--z-loss-weight 1e-4` in low-bit spine healing recipes. | Wired in `tools/sandrune/distill_recipes.py` |
| 7 | **Matched small-canary + local NVMe staging + vibe-test gate** | Mystery #1-4 & vampire bug burn real GPU hours silently even when loss curves look smooth | Before any Higgsfield H200 / Kaggle multi-hour run: (a) stage shards to local `/tmp` NVMe (never network FS), (b) run a 5-min canary validating RNG rank seeds, exact decay step count, sequence-level pre-shuffle, and assistant masks, (c) print & visually inspect 3 rendered chat-template samples (`custom_instructions=None` check!). | Operational checklist for all GPU lanes |

---

## 3. Links & Verification Notes
- Raw MDX copy on `g2`: `/home/simon/wiki/raw/articles/huggingface-smol-training-playbook-2025.mdx`
- Curated org wiki pages: `g2:/home/simon/wiki/concepts/smol-training-playbook-pretraining-and-architecture.md`, `g2:/home/simon/wiki/concepts/smol-training-playbook-posttraining-and-adaptations.md`
- Cross-agent skill: `smol-training-playbook`
- Caveats: Quantitative Qwen3 on-policy KD gains and SmolLM3 ablation curves are cited from Hugging Face's published playbook (`2025-10` snapshots) and have not yet been re-measured on Kyanite's LFM3/Qwen4/Cascade-3 checkpoints. Treat `--on-policy-ratio`, `--think-mix-ratio`, and `--preference-loss apo_zero` as ablation candidates to screen on a cheap canary first.
