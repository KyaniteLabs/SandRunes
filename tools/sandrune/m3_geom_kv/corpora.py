"""Deterministic held-out Parquet corpora & strictly disjoint calibration split.

Uses only Parquet-backed HuggingFace datasets (no legacy dataset Python scripts):
  - Calibration split (disjoint from eval):
      * Salesforce/wikitext (wikitext-2-raw-v1, train)
      * codeparrot/codeparrot-clean-valid (even SHA-256 hash files only)
  - Eval Stratum 1 (prose_long):
      * Salesforce/wikitext (wikitext-2-raw-v1, test)
  - Eval Stratum 2 (code_long):
      * codeparrot/codeparrot-clean-valid (odd SHA-256 hash files only, len >= 2000 chars)
  - Eval Stratum 3 (retrieval_long):
      * zai-org/LongBench-v2 (4-choice MCQ tasks from Long Document QA & Code Repository Understanding)
      * Real-haystack multi-depth exact code-symbol / config-token NIAH embedded in held-out
        codeparrot & LongBench-v2 documents at depths [0.10, 0.30, 0.50, 0.70, 0.90]
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from . import EVAL_STRATA


@dataclass(frozen=True)
class TokenWindowSample:
    stratum: str
    sample_id: str
    input_ids: list[int]
    eval_start_idx: int  # Only compute KLD/PPL over [eval_start_idx, len)


@dataclass(frozen=True)
class LongBenchMCQSample:
    sample_id: str
    domain: str
    sub_domain: str
    prompt_ids: list[int]
    choice_ids: dict[str, list[int]]  # "A".."D" -> token IDs (including leading space if needed)
    gold_letter: str


@dataclass(frozen=True)
class NIAHSample:
    sample_id: str
    depth: float
    needle_key: str
    needle_value: str
    prompt_ids: list[int]


def _is_odd_sha256(text: str) -> bool:
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
    return (digest[0] & 1) == 1


def _pack_non_overlapping_windows(
    token_stream: list[int],
    seq_len: int,
    max_windows: int,
    stratum: str,
    prefix: str,
    *,
    start_offset: int = 0,
) -> list[TokenWindowSample]:
    samples: list[TokenWindowSample] = []
    avail_tokens = max(0, len(token_stream) - start_offset)
    n_avail = avail_tokens // seq_len
    for i in range(min(max_windows, n_avail)):
        off = start_offset + i * seq_len
        chunk = token_stream[off : off + seq_len]
        samples.append(
            TokenWindowSample(
                stratum=stratum,
                sample_id=f"{prefix}_w{i}_L{seq_len}",
                input_ids=chunk,
                eval_start_idx=min(256, seq_len // 4),
            )
        )
    return samples


def _load_hf_datasets() -> tuple[Any, Any, Any]:
    from datasets import load_dataset

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cp_valid = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    lb2 = load_dataset("zai-org/LongBench-v2", split="train")
    return wt_train, wt_test, cp_valid, lb2  # type: ignore[return-value]


def _tokenize_stream(tokenizer: Any, texts: list[str], min_tokens: int) -> list[int]:
    stream: list[int] = []
    eos = tokenizer.eos_token_id
    for txt in texts:
        if not txt or not txt.strip():
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        stream.extend(ids)
        if eos is not None:
            stream.append(int(eos))
        if len(stream) >= min_tokens:
            break
    return stream


def _format_longbench_prompt(row: dict[str, Any], tokenizer: Any, max_ctx_tokens: int) -> LongBenchMCQSample | None:
    ans = str(row.get("answer") or "").strip().upper()
    if ans not in ("A", "B", "C", "D"):
        return None
    context = str(row.get("context") or "")
    question = str(row.get("question") or "")
    choices = {
        "A": str(row.get("choice_A") or ""),
        "B": str(row.get("choice_B") or ""),
        "C": str(row.get("choice_C") or ""),
        "D": str(row.get("choice_D") or ""),
    }
    if not context.strip() or not question.strip():
        return None

    header = "Read the following reference text carefully and answer the multiple-choice question.\n\n[REFERENCE]\n"
    footer = (
        f"\n[/REFERENCE]\n\nQuestion: {question}\n"
        f"A) {choices['A']}\nB) {choices['B']}\nC) {choices['C']}\nD) {choices['D']}\n"
        "Answer with only the option letter (A, B, C, or D): "
    )
    h_ids = tokenizer.encode(header, add_special_tokens=False)
    f_ids = tokenizer.encode(footer, add_special_tokens=False)
    budget = max(256, max_ctx_tokens - len(h_ids) - len(f_ids) - 16)
    c_ids = tokenizer.encode(context, add_special_tokens=False)
    if len(c_ids) > budget:
        # Preserve start + tail of document so both overview and late details remain in context.
        head_keep = budget // 2
        tail_keep = budget - head_keep
        c_ids = c_ids[:head_keep] + c_ids[-tail_keep:]

    bos = [int(tokenizer.bos_token_id)] if tokenizer.bos_token_id is not None else []
    prompt_ids = bos + h_ids + c_ids + f_ids
    choice_ids = {k: tokenizer.encode(k, add_special_tokens=False)[:1] for k in ("A", "B", "C", "D")}
    if any(len(v) == 0 for v in choice_ids.values()):
        return None
    return LongBenchMCQSample(
        sample_id=str(row.get("_id") or hash(question)),
        domain=str(row.get("domain") or ""),
        sub_domain=str(row.get("sub_domain") or ""),
        prompt_ids=prompt_ids,
        choice_ids=choice_ids,
        gold_letter=ans,
    )


def _build_niah_samples(
    haystack_texts: list[str],
    tokenizer: Any,
    seq_len: int,
    depths: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90),
    n_repeats_per_depth: int = 1,
    *,
    seed_salt: str = "",
) -> list[NIAHSample]:
    """Build exact code-symbol / config-token retrieval needles embedded in real code/doc haystacks."""
    samples: list[NIAHSample] = []
    # Concatenate held-out real files into token blocks so each haystack is real prose/code.
    base_stream = _tokenize_stream(tokenizer, haystack_texts, min_tokens=seq_len * 3)
    if len(base_stream) < seq_len:
        return samples

    idx = 0
    for rep in range(n_repeats_per_depth):
        for depth in depths:
            salt_part = f":{seed_salt}" if seed_salt else ""
            tag = hashlib.sha256(f"m3-niah{salt_part}:{seq_len}:{rep}:{depth}".encode()).hexdigest()[:10].upper()
            n_key = f"SANDRUNE_AUTH_KEY_{seed_salt.upper() + '_' if seed_salt else ''}{rep}_{int(depth * 100)}"
            n_val = f"KR-{tag[:5]}-{tag[5:]}"
            needle_txt = f"\n# [CONFIG_RECORD] {n_key} = \"{n_val}\"\n"
            query_txt = f"\n# Retrieve exact value of {n_key} from above.\n{n_key} = \""
            needle_ids = tokenizer.encode(needle_txt, add_special_tokens=False)
            query_ids = tokenizer.encode(query_txt, add_special_tokens=False)

            hay_budget = max(256, seq_len - len(needle_ids) - len(query_ids) - 32)
            start_off = (idx * 512) % max(1, len(base_stream) - hay_budget)
            hay_ids = base_stream[start_off : start_off + hay_budget]
            insert_pos = int(round(depth * len(hay_ids)))
            prompt_ids = hay_ids[:insert_pos] + needle_ids + hay_ids[insert_pos:] + query_ids

            samples.append(
                NIAHSample(
                    sample_id=f"niah_L{seq_len}_d{int(depth * 100)}_r{rep}",
                    depth=depth,
                    needle_key=n_key,
                    needle_value=n_val,
                    prompt_ids=prompt_ids,
                )
            )
            idx += 1
    return samples


def _hash_token_ids(ids: list[int]) -> str:
    h = hashlib.sha256()
    for tid in ids:
        h.update(int(tid).to_bytes(4, "little", signed=True))
    return h.hexdigest()[:16]


@dataclass
class CorpusBundle:
    calib_windows: list[TokenWindowSample]
    eval_windows: dict[int, dict[str, list[TokenWindowSample]]]  # seq_len -> stratum -> windows
    longbench_mcqs: dict[int, list[LongBenchMCQSample]]  # seq_len -> samples
    niah_samples: dict[int, list[NIAHSample]]  # seq_len -> samples
    fingerprints: dict[str, Any] | None = None


def assemble_corpus_bundle_from_texts(
    tokenizer: Any,
    *,
    wt_calib_texts: list[str],
    wt_eval_texts: list[str],
    cp_calib_texts: list[str],
    cp_eval_texts: list[str],
    cp_niah_texts: list[str],
    lb_ordered: list[dict[str, Any]],
    seq_lens: tuple[int, ...] = (4096,),
    calib_windows: int = 4,
    calib_seq_len: int = 2048,
    eval_windows_per_stratum: int = 3,
    n_longbench: int = 12,
    n_niah_repeats: int = 1,
    eval_split: str = "diagnostic",
) -> CorpusBundle:
    """Assemble disjoint calibration + evaluation windows/tasks with cryptographic hash verification."""
    max_seq = max(seq_lens)
    pilot_skip = 8192 if eval_split == "wide_confirm" else 0
    if eval_split == "wide_confirm":
        min_eval_toks = pilot_skip + eval_windows_per_stratum * sum(seq_lens) + max_seq
    else:
        min_eval_toks = max_seq * (eval_windows_per_stratum + 1)
    min_calib_toks = calib_seq_len * (calib_windows + 1)

    calib_prose = _tokenize_stream(tokenizer, wt_calib_texts, min_calib_toks // 2 + calib_seq_len)
    calib_code = _tokenize_stream(tokenizer, cp_calib_texts, min_calib_toks // 2 + calib_seq_len)
    calib_list = _pack_non_overlapping_windows(
        calib_prose, calib_seq_len, max(1, calib_windows // 2), "calib_prose", "calp"
    ) + _pack_non_overlapping_windows(
        calib_code, calib_seq_len, max(1, calib_windows - max(1, calib_windows // 2)), "calib_code", "calc"
    )

    prose_stream = _tokenize_stream(tokenizer, wt_eval_texts, min_eval_toks)
    code_stream = _tokenize_stream(tokenizer, cp_eval_texts, min_eval_toks)

    ret_kld_texts = [
        f"{r.get('context', '')}\nQuestion: {r.get('question', '')}\n"
        for r in lb_ordered[:60]
        if str(r.get("context") or "").strip()
    ]
    ret_stream = _tokenize_stream(tokenizer, ret_kld_texts, min_eval_toks)

    eval_windows: dict[int, dict[str, list[TokenWindowSample]]] = {}
    longbench_mcqs: dict[int, list[LongBenchMCQSample]] = {}
    niah_samples: dict[int, list[NIAHSample]] = {}

    # In wide_confirm, advance non-overlapping cursors across seq_lens AFTER skipping pilot's 8192 tokens.
    prose_off = pilot_skip
    code_off = pilot_skip
    ret_off = pilot_skip
    mcq_rows = lb_ordered[6:] if eval_split == "wide_confirm" else lb_ordered
    niah_texts = (cp_niah_texts[25:] if len(cp_niah_texts) > 35 else cp_niah_texts) if eval_split == "wide_confirm" else (cp_niah_texts or cp_eval_texts[-30:])

    for slen in seq_lens:
        w_prose = _pack_non_overlapping_windows(prose_stream, slen, eval_windows_per_stratum, EVAL_STRATA[0], "prose", start_offset=prose_off)
        w_code = _pack_non_overlapping_windows(code_stream, slen, eval_windows_per_stratum, EVAL_STRATA[1], "code", start_offset=code_off)
        w_ret = _pack_non_overlapping_windows(ret_stream, slen, eval_windows_per_stratum, EVAL_STRATA[2], "retr", start_offset=ret_off)
        if eval_split == "wide_confirm":
            prose_off += len(w_prose) * slen
            code_off += len(w_code) * slen
            ret_off += len(w_ret) * slen
        eval_windows[slen] = {
            EVAL_STRATA[0]: w_prose,
            EVAL_STRATA[1]: w_code,
            EVAL_STRATA[2]: w_ret,
        }
        mcqs: list[LongBenchMCQSample] = []
        for row in mcq_rows:
            sample = _format_longbench_prompt(row, tokenizer, max_ctx_tokens=slen)
            if sample is not None:
                mcqs.append(sample)
                if len(mcqs) >= n_longbench:
                    break
        longbench_mcqs[slen] = mcqs
        niah_samples[slen] = _build_niah_samples(
            niah_texts,
            tokenizer,
            seq_len=slen,
            n_repeats_per_depth=n_niah_repeats,
            seed_salt="wide" if eval_split == "wide_confirm" else "",
        )

    calib_hashes = {_hash_token_ids(w.input_ids) for w in calib_list}
    eval_hashes_by_seq: dict[str, dict[str, list[str]]] = {}
    all_eval_hashes: set[str] = set()
    seq_sets: dict[int, set[str]] = {}
    for slen, st_map in eval_windows.items():
        eval_hashes_by_seq[str(slen)] = {}
        sset: set[str] = set()
        for st, wlist in st_map.items():
            hlist = [_hash_token_ids(w.input_ids) for w in wlist]
            eval_hashes_by_seq[str(slen)][st] = hlist
            sset.update(hlist)
            all_eval_hashes.update(hlist)
        seq_sets[slen] = sset

    assert calib_hashes.isdisjoint(all_eval_hashes), "Calibration/eval window hash overlap detected!"
    cross_seq_overlap = 0
    if eval_split == "wide_confirm":
        seen_across_seqs: set[str] = set()
        for slen in seq_lens:
            inter = seen_across_seqs & seq_sets[slen]
            cross_seq_overlap += len(inter)
            seen_across_seqs.update(seq_sets[slen])
        assert cross_seq_overlap == 0, f"Cross-seq_len window reuse detected in wide_confirm: {cross_seq_overlap}"

    mcq_ids_by_seq = {str(slen): [m.sample_id for m in longbench_mcqs[slen]] for slen in seq_lens}
    niah_hashes_by_seq = {str(slen): [_hash_token_ids(n.prompt_ids) for n in niah_samples[slen]] for slen in seq_lens}
    fingerprints = {
        "eval_split": eval_split,
        "pilot_prefix_tokens_skipped": pilot_skip,
        "calib_eval_window_overlap": len(calib_hashes & all_eval_hashes),
        "cross_seq_len_window_overlap": cross_seq_overlap,
        "calib_window_hashes": sorted(calib_hashes),
        "eval_window_hashes_by_seq": eval_hashes_by_seq,
        "longbench_mcq_ids_by_seq": mcq_ids_by_seq,
        "niah_prompt_hashes_by_seq": niah_hashes_by_seq,
    }
    return CorpusBundle(
        calib_windows=calib_list,
        eval_windows=eval_windows,
        longbench_mcqs=longbench_mcqs,
        niah_samples=niah_samples,
        fingerprints=fingerprints,
    )


def load_corpus_bundle(
    tokenizer: Any,
    *,
    seq_lens: tuple[int, ...] = (4096,),
    calib_windows: int = 4,
    calib_seq_len: int = 2048,
    eval_windows_per_stratum: int = 3,
    n_longbench: int = 12,
    n_niah_repeats: int = 1,
    eval_split: str = "diagnostic",
) -> CorpusBundle:
    """Load strictly disjoint calibration & 3-stratum held-out eval datasets from Parquet."""
    from datasets import load_dataset

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    cp_valid = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    lb2 = load_dataset("zai-org/LongBench-v2", split="train")

    # Partition codeparrot strictly by content SHA-256 parity: even -> calib, odd -> eval.
    cp_calib_texts: list[str] = []
    cp_eval_texts: list[str] = []
    cp_niah_texts: list[str] = []
    for i, row in enumerate(cp_valid):
        content = str(row.get("content") or "")
        if len(content) < 2000:
            continue
        repo = str(row.get("repo_name") or "unknown")
        path = str(row.get("path") or f"file_{i}.py")
        formatted = f"# FILE: {repo}/{path}\n{content}\n"
        if _is_odd_sha256(content):
            if len(cp_eval_texts) < 260:
                cp_eval_texts.append(formatted)
            elif len(cp_niah_texts) < 90:
                cp_niah_texts.append(formatted)
        else:
            if len(cp_calib_texts) < 80:
                cp_calib_texts.append(formatted)
        if len(cp_calib_texts) >= 80 and len(cp_eval_texts) >= 260 and len(cp_niah_texts) >= 90:
            break

    wt_calib_texts = [str(r.get("text") or "") for r in wt_train.select(range(min(6000, len(wt_train))))]
    wt_eval_texts = [str(r.get("text") or "") for r in wt_test]

    # Retrieval KLD windows come from held-out LongBench-v2 documents (code + single-doc QA).
    lb_priority_rows: list[dict[str, Any]] = []
    lb_other_rows: list[dict[str, Any]] = []
    for row in lb2:
        dom = str(row.get("domain") or "").lower()
        sub = str(row.get("sub_domain") or "").lower()
        if "code" in dom or "repo" in sub or "single-document" in dom:
            lb_priority_rows.append(row)
        else:
            lb_other_rows.append(row)
    lb_ordered = lb_priority_rows + lb_other_rows

    return assemble_corpus_bundle_from_texts(
        tokenizer,
        wt_calib_texts=wt_calib_texts,
        wt_eval_texts=wt_eval_texts,
        cp_calib_texts=cp_calib_texts,
        cp_eval_texts=cp_eval_texts,
        cp_niah_texts=cp_niah_texts,
        lb_ordered=lb_ordered,
        seq_lens=seq_lens,
        calib_windows=calib_windows,
        calib_seq_len=calib_seq_len,
        eval_windows_per_stratum=eval_windows_per_stratum,
        n_longbench=n_longbench,
        n_niah_repeats=n_niah_repeats,
        eval_split=eval_split,
    )
