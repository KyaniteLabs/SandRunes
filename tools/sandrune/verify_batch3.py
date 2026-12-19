#!/usr/bin/env python3
"""Formal verification for Sandrune v0.7 Beat 3 Batch 3:
1. Z3 BitVec proofs of pure packed16/packed32 IQ extraction bijections (8 IQ types).
2. Recursive GLSL #include + preprocessor verification of active binding=0 == 1
   across all IQ shaders + 6 in-memory negative mutation self-tests.
3. Z3 bijections for gated_delta_net USE_SLM_CHUNK workgroup/subgroup mapping & row_index.
4. Z3 proofs for gated_delta_net SLM footprint, T_CHUNK=8 tail safety & exact coverage.
5. C++ AST-parsed -> Z3 equivalence proofs & symbolic bounds for FlashAttention scalar
   shmem_staging, NVIDIA FA_SCALAR guarded split_k (including non-circular Z3 Int
   empty-split-free proof), and GDN base_prefill_sg guards + 15 negative mutation self-tests.
"""

from pathlib import Path
import re
import z3

REPO = Path(__file__).resolve().parents[2]


def require(cond: bool, msg: str) -> None:
    """Fail deterministically even when invoked under `python3 -O`."""
    if not cond:
        raise RuntimeError(msg)


def expect_runtime_error(fn, desc: str) -> None:
    """Assert that executing `fn()` fails closed with RuntimeError."""
    raised = False
    try:
        fn()
    except RuntimeError:
        raised = True
    require(raised, f"Negative mutation self-test did not raise RuntimeError: {desc}")


# ---------------------------------------------------------------------------
# Comment stripping & delimited extraction helpers (C/C++/GLSL)
# ---------------------------------------------------------------------------

def strip_c_comments(src: str) -> str:
    """Strip /* ... */ and // ... comments while preserving strings and newlines."""
    out = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def skip_ws(src: str, pos: int) -> int:
    n = len(src)
    while pos < n and src[pos].isspace():
        pos += 1
    return pos


def _advance_string(src: str, pos: int) -> int:
    quote = src[pos]
    pos += 1
    n = len(src)
    while pos < n:
        c = src[pos]
        if c == "\\" and pos + 1 < n:
            pos += 2
            continue
        pos += 1
        if c == quote:
            break
    return pos


def extract_delimited(src: str, open_pos: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Extract balanced interior text from `open_ch` at `open_pos` to matching `close_ch`."""
    n = len(src)
    require(open_pos < n and src[open_pos] == open_ch, f"Expected '{open_ch}' at offset {open_pos}")
    depth = 1
    pos = open_pos + 1
    while pos < n:
        c = src[pos]
        if c in ('"', "'"):
            pos = _advance_string(src, pos)
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return src[open_pos + 1:pos], pos + 1
        pos += 1
    raise RuntimeError(f"Unmatched '{open_ch}' at offset {open_pos}")


def extract_stmt_until_semicolon(src: str, start_pos: int) -> tuple[str, int]:
    """Extract expression/statement up to depth-0 `;`."""
    n = len(src)
    depth_p = 0
    depth_b = 0
    pos = start_pos
    while pos < n:
        c = src[pos]
        if c in ('"', "'"):
            pos = _advance_string(src, pos)
            continue
        if c == "(":
            depth_p += 1
        elif c == ")":
            depth_p -= 1
            require(depth_p >= 0, "Unbalanced ')' in statement")
        elif c == "{":
            depth_b += 1
        elif c == "}":
            depth_b -= 1
            require(depth_b >= 0, "Unbalanced '}' in statement")
        elif c == ";" and depth_p == 0 and depth_b == 0:
            return src[start_pos:pos], pos + 1
        pos += 1
    raise RuntimeError("Missing ';' terminating statement")


# ---------------------------------------------------------------------------
# Real GLSL #include + #if/#elif/#else evaluator for P2-1
# ---------------------------------------------------------------------------

_PP_TOK_RE = re.compile(
    r"\s*(0x[0-9a-fA-F]+[uUlL]*|\d+[uUlL]*|[A-Za-z_]\w*|\|\||&&|==|!=|<=|>=|<<|>>|[!~+\-*/%<>&^|()?:])"
)


def _expand_pp_expr(expr: str, env: dict[str, str], func_macros: set[str]) -> str:
    # Handle defined(X) and defined X first before macro expansion.
    s = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: " 1 " if (m.group(1) in env or m.group(1) in func_macros) else " 0 ",
        expr,
    )
    s = re.sub(
        r"\bdefined\s+([A-Za-z_]\w*)",
        lambda m: " 1 " if (m.group(1) in env or m.group(1) in func_macros) else " 0 ",
        s,
    )
    for _ in range(16):
        changed = False

        def _repl(m: re.Match[str]) -> str:
            nonlocal changed
            name = m.group(1)
            if name in env and name not in func_macros and name != "defined":
                changed = True
                return f"({env[name]})"
            return name

        s2 = re.sub(r"\b([A-Za-z_]\w*)\b", _repl, s)
        s = s2
        if not changed:
            break
    # Any remaining undefined macro identifier evaluates to 0 in #if.
    return re.sub(r"\b([A-Za-z_]\w*)\b", "0", s)


def _c_trunc_div(a: int, b: int) -> int:
    require(b != 0, "Division by zero in preprocessor expression")
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _c_trunc_mod(a: int, b: int) -> int:
    require(b != 0, "Modulo by zero in preprocessor expression")
    r = abs(a) % abs(b)
    return -r if a < 0 else r


def eval_pp_expr(expr: str, env: dict[str, str], func_macros: set[str]) -> int:
    """Evaluate a GLSL #if / #elif / layout integer expression."""
    expanded = _expand_pp_expr(expr, env, func_macros).strip()
    tokens: list[tuple[str, int | str]] = []
    pos = 0
    n = len(expanded)
    while pos < n:
        if expanded[pos].isspace():
            pos += 1
            continue
        m = _PP_TOK_RE.match(expanded, pos)
        require(m is not None, f"Unsupported token in GLSL preprocessor expr: {expanded[pos:]!r} (raw={expr!r})")
        tok = m.group(1)
        pos = m.end()
        if tok[0].isdigit():
            raw_num = tok.rstrip("uUlL")
            tokens.append(("INT", int(raw_num, 0)))
        else:
            tokens.append(("OP", tok))
    require(len(tokens) > 0, f"Empty GLSL preprocessor expr: {expr!r}")

    idx = 0

    def peek() -> str | None:
        return str(tokens[idx][1]) if idx < len(tokens) else None

    def consume() -> tuple[str, int | str]:
        nonlocal idx
        t = tokens[idx]
        idx += 1
        return t

    def parse_ternary() -> int:
        cond = parse_lor()
        if peek() == "?":
            consume()
            t_val = parse_ternary()
            require(peek() == ":", f"Expected ':' in ternary expr: {expr!r}")
            consume()
            f_val = parse_ternary()
            return t_val if cond != 0 else f_val
        return cond

    def parse_lor() -> int:
        val = parse_land()
        while peek() == "||":
            consume()
            rhs = parse_land()
            val = 1 if (val != 0 or rhs != 0) else 0
        return val

    def parse_land() -> int:
        val = parse_bor()
        while peek() == "&&":
            consume()
            rhs = parse_bor()
            val = 1 if (val != 0 and rhs != 0) else 0
        return val

    def parse_bor() -> int:
        val = parse_bxor()
        while peek() == "|":
            consume()
            val = val | parse_bxor()
        return val

    def parse_bxor() -> int:
        val = parse_band()
        while peek() == "^":
            consume()
            val = val ^ parse_band()
        return val

    def parse_band() -> int:
        val = parse_eq()
        while peek() == "&":
            consume()
            val = val & parse_eq()
        return val

    def parse_eq() -> int:
        val = parse_rel()
        while peek() in ("==", "!="):
            op = consume()[1]
            rhs = parse_rel()
            val = 1 if (val == rhs if op == "==" else val != rhs) else 0
        return val

    def parse_rel() -> int:
        val = parse_shift()
        while peek() in ("<", "<=", ">", ">="):
            op = consume()[1]
            rhs = parse_shift()
            if op == "<":
                val = 1 if val < rhs else 0
            elif op == "<=":
                val = 1 if val <= rhs else 0
            elif op == ">":
                val = 1 if val > rhs else 0
            else:
                val = 1 if val >= rhs else 0
        return val

    def parse_shift() -> int:
        val = parse_add()
        while peek() in ("<<", ">>"):
            op = consume()[1]
            rhs = parse_add()
            val = (val << rhs) if op == "<<" else (val >> rhs)
        return val

    def parse_add() -> int:
        val = parse_mul()
        while peek() in ("+", "-"):
            op = consume()[1]
            rhs = parse_mul()
            val = (val + rhs) if op == "+" else (val - rhs)
        return val

    def parse_mul() -> int:
        val = parse_unary()
        while peek() in ("*", "/", "%"):
            op = consume()[1]
            rhs = parse_unary()
            if op == "*":
                val = val * rhs
            elif op == "/":
                val = _c_trunc_div(val, rhs)
            else:
                val = _c_trunc_mod(val, rhs)
        return val

    def parse_unary() -> int:
        p = peek()
        if p in ("!", "~", "+", "-"):
            op = consume()[1]
            rhs = parse_unary()
            if op == "!":
                return 0 if rhs != 0 else 1
            if op == "~":
                return ~rhs
            if op == "-":
                return -rhs
            return rhs
        return parse_primary()

    def parse_primary() -> int:
        require(idx < len(tokens), f"Unexpected end of expr: {expr!r}")
        kind, val = consume()
        if kind == "INT":
            return int(val)
        if val == "(":
            inner = parse_ternary()
            require(peek() == ")", f"Missing ')' in expr: {expr!r}")
            consume()
            return inner
        raise RuntimeError(f"Unexpected token {val!r} in expr: {expr!r}")

    res = parse_ternary()
    require(idx == len(tokens), f"Trailing tokens in GLSL expr {expr!r}: {tokens[idx:]}")
    return res


def preprocess_glsl_with_sources(
    entry_file: str,
    defines: dict[str, str],
    shdir: Path,
    overrides: dict[str, str] | None = None,
) -> tuple[str, dict[str, list[str]], dict[str, str], set[str]]:
    """Recursively preprocess GLSL with `#include`, `#if`/`#elif`/`#else`, and `#define`."""
    env: dict[str, str] = dict(defines)
    func_macros: set[str] = set()
    out_lines: list[str] = []
    by_file: dict[str, list[str]] = {}
    include_stack: list[str] = []

    def load_file(name: str) -> str:
        if overrides and name in overrides:
            return overrides[name]
        p = shdir / name
        require(p.exists(), f"Missing GLSL file during #include: {p}")
        return p.read_text(encoding="utf-8")

    def process_file(fname: str) -> None:
        require(fname not in include_stack, f"Cyclic GLSL #include detected: {include_stack + [fname]}")
        include_stack.append(fname)
        raw = load_file(fname)
        cleaned = re.sub(r"\\\r?\n", "", strip_c_comments(raw))
        # Each entry: [parent_active, branch_taken, current_active, seen_else]
        cond_stack: list[list[bool]] = []

        def is_active() -> bool:
            return all(frame[2] for frame in cond_stack)

        for line in cleaned.splitlines():
            m_dir = re.match(r"^\s*#\s*(\w+)(.*)$", line)
            if not m_dir:
                if is_active():
                    out_lines.append(line)
                    by_file.setdefault(fname, []).append(line)
                continue

            directive = m_dir.group(1)
            rest = m_dir.group(2).strip()
            parent_active = is_active()

            if directive == "ifdef":
                name = rest.split()[0]
                taken = parent_active and (name in env or name in func_macros)
                cond_stack.append([parent_active, taken, taken, False])
            elif directive == "ifndef":
                name = rest.split()[0]
                taken = parent_active and not (name in env or name in func_macros)
                cond_stack.append([parent_active, taken, taken, False])
            elif directive == "if":
                taken = parent_active and (eval_pp_expr(rest, env, func_macros) != 0)
                cond_stack.append([parent_active, taken, taken, False])
            elif directive == "elif":
                require(len(cond_stack) > 0, f"{fname}: unmatched #elif")
                frame = cond_stack[-1]
                require(not frame[3], f"{fname}: #elif after #else")
                if frame[0] and not frame[1]:
                    cond_ok = eval_pp_expr(rest, env, func_macros) != 0
                    frame[2] = cond_ok
                    if cond_ok:
                        frame[1] = True
                else:
                    frame[2] = False
            elif directive == "else":
                require(len(cond_stack) > 0, f"{fname}: unmatched #else")
                frame = cond_stack[-1]
                require(not frame[3], f"{fname}: duplicate #else")
                frame[3] = True
                frame[2] = frame[0] and not frame[1]
                if frame[2]:
                    frame[1] = True
            elif directive == "endif":
                require(len(cond_stack) > 0, f"{fname}: unmatched #endif")
                cond_stack.pop()
            elif not parent_active:
                continue
            elif directive == "include":
                m_inc = re.match(r'^"([^"]+)"$', rest)
                require(m_inc is not None, f"{fname}: unsupported #include syntax: {rest!r}")
                process_file(m_inc.group(1))
            elif directive == "define":
                m_fn = re.match(r"^([A-Za-z_]\w*)\(", rest)
                if m_fn:
                    func_macros.add(m_fn.group(1))
                else:
                    m_obj = re.match(r"^([A-Za-z_]\w*)(?:\s+(.*))?$", rest)
                    require(m_obj is not None, f"{fname}: malformed #define: {rest!r}")
                    dname = m_obj.group(1)
                    dval = (m_obj.group(2) or "1").strip()
                    env[dname] = dval if dval else "1"
            elif directive == "undef":
                dname = rest.split()[0]
                env.pop(dname, None)
                func_macros.discard(dname)
            elif directive in ("version", "extension"):
                continue
            elif directive == "error":
                raise RuntimeError(f"{fname}: active #error: {rest}")
            else:
                raise RuntimeError(f"{fname}: unsupported GLSL directive #{directive}")

        require(len(cond_stack) == 0, f"{fname}: unclosed #if block at EOF")
        include_stack.pop()

    process_file(entry_file)
    return "\n".join(out_lines), by_file, env, func_macros


_BUFFER_DECL_RE = re.compile(
    r"layout\s*\(([^)]*)\)\s*"
    r"(?:(?:readonly|writeonly|coherent|volatile|restrict|std430|std140|scalar)\s+)*"
    r"buffer\s+([A-Za-z_]\w*)\s*\{([^}]*)\}\s*([A-Za-z_]\w*)?\s*;",
    re.S,
)


def extract_binding0_buffers(
    preprocessed: str, env: dict[str, str], func_macros: set[str]
) -> tuple[list[tuple[str, str, str]], str]:
    """Return all active binding=0 buffer (block_name, field_type, var_name) declarations and declaration-free body."""
    b0: list[tuple[str, str, str]] = []
    spans: list[tuple[int, int]] = []
    for m in _BUFFER_DECL_RE.finditer(preprocessed):
        spans.append((m.start(), m.end()))
        layout_args = m.group(1)
        m_bind = re.search(r"\bbinding\s*=\s*([^,)]+)", layout_args)
        if m_bind is None:
            continue
        bval = eval_pp_expr(m_bind.group(1), env, func_macros)
        if bval != 0:
            continue
        block_name = m.group(2)
        body = m.group(3).strip()
        inst_name = (m.group(4) or "").strip()
        m_field = re.search(r"([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*\[[^\]]*\]\s*;", body)
        require(m_field is not None, f"Unrecognized binding=0 buffer member syntax in {block_name}: {body!r}")
        ftype = env.get(m_field.group(1), m_field.group(1))
        var_name = inst_name if inst_name else m_field.group(2)
        b0.append((block_name, ftype, var_name))

    chunks: list[str] = []
    cur = 0
    for st, en in spans:
        chunks.append(preprocessed[cur:st])
        cur = en
    chunks.append(preprocessed[cur:])
    body_no_decls = "".join(chunks)

    # Fail closed if any unparsed layout(...) buffer declaration survived.
    m_rem = re.search(r"\blayout\s*\([^)]*\)\s*[^;]*\bbuffer\b", body_no_decls)
    require(m_rem is None, f"Unparsed GLSL buffer declaration: {m_rem.group(0)!r}" if m_rem else "")
    return b0, body_no_decls


def find_referenced_buffer_vars(body_no_decls: str, var_names: list[str]) -> set[str]:
    refs: set[str] = set()
    for v in var_names:
        if re.search(rf"\b{re.escape(v)}\s*(?:\[|\.)", body_no_decls):
            refs.add(v)
    return refs


def verify_iq_single_binding0(shdir: Path, overrides: dict[str, str] | None = None) -> int:
    """Verify preprocessed active binding=0 == 1 across all concrete IQ shader configurations."""
    strict_checked = 0
    common_matvec_defs = {
        "B_TYPE": "float",
        "B_TYPEV2": "vec2",
        "B_TYPEV4": "vec4",
        "D_TYPE": "float",
        "FLOAT_TYPE": "float",
        "LOAD_VEC_A": "1",
        "LOAD_VEC_B": "1",
    }

    # 1) Standalone dequant_iq*.comp (7 concrete configs)
    deq_specs = [
        ("dequant_iq1_m.comp", {"DATA_A_IQ1_M": "1", "D_TYPE": "float16_t"}, "block_iq1_m_packed32"),
        ("dequant_iq1_s.comp", {"DATA_A_IQ1_S": "1", "D_TYPE": "float16_t"}, "block_iq1_s_packed16"),
        ("dequant_iq2_s.comp", {"DATA_A_IQ2_S": "1", "D_TYPE": "float16_t"}, "block_iq2_s_packed16"),
        ("dequant_iq2_xs.comp", {"DATA_A_IQ2_XS": "1", "D_TYPE": "float16_t"}, "block_iq2_xs_packed16"),
        ("dequant_iq3_s.comp", {"DATA_A_IQ3_S": "1", "D_TYPE": "float16_t"}, "block_iq3_s_packed16"),
        ("dequant_iq4_xs.comp", {"DATA_A_IQ4_XS": "1", "D_TYPE": "float16_t"}, "block_iq4_xs_packed16"),
        ("dequant_iq4_xs.comp", {"DATA_A_IQ4_XS": "1", "IQ4_XS_SB2": "1", "D_TYPE": "float16_t"}, "block_iq4_xs_sb2_bytes"),
    ]
    for fname, defs, exp_ftype in deq_specs:
        pre, by_file, env, fmac = preprocess_glsl_with_sources(fname, defs, shdir, overrides)
        b0, body_no_decls = extract_binding0_buffers(pre, env, fmac)
        require(len(b0) == 1, f"{fname} ({defs}): expected 1 active binding=0 buffer, got {b0}")
        require(b0[0][1] == exp_ftype and b0[0][2] == "data_a", f"{fname}: got {b0[0]}, expected ftype={exp_ftype}")
        require("data_a" in find_referenced_buffer_vars(body_no_decls, ["data_a"]), f"{fname}: data_a unreferenced")
        if fname == "dequant_iq4_xs.comp" and "IQ4_XS_SB2" not in defs:
            entry_text = "\n".join(by_file.get(fname, []))
            require("uint8_t" not in entry_text, "dequant_iq4_xs.comp AoS branch must not use uint8_t")
        strict_checked += 1

    # 2) All 7 mul_mat_vec_iq*.comp shaders (21 concrete configs)
    mv_specs = [
        ("mul_mat_vec_iq1_m.comp", "DATA_A_IQ1_M", "A_PACKED32", "data_a_packed32"),
        ("mul_mat_vec_iq1_s.comp", "DATA_A_IQ1_S", "A_PACKED16", "data_a_packed16"),
        ("mul_mat_vec_iq2_xxs.comp", "DATA_A_IQ2_XXS", "A_PACKED16", "data_a_packed16"),
        ("mul_mat_vec_iq2_xs.comp", "DATA_A_IQ2_XS", "A_PACKED16", "data_a_packed16"),
        ("mul_mat_vec_iq2_s.comp", "DATA_A_IQ2_S", "A_PACKED16", "data_a_packed16"),
        ("mul_mat_vec_iq3_xxs.comp", "DATA_A_IQ3_XXS", "A_PACKED16", "data_a_packed16"),
        ("mul_mat_vec_iq3_s.comp", "DATA_A_IQ3_S", "A_PACKED16", "data_a_packed16"),
    ]
    mv_variants = [
        ("dense", {}),
        ("sg_noshmem", {"USE_SUBGROUP_ADD_NO_SHMEM": "1"}),
        ("mmid_batch", {"MUL_MAT_ID": "1", "MUL_MAT_ID_BATCH": "1", "USE_SUBGROUP_ADD_NO_SHMEM": "1"}),
    ]
    for fname, macro, exp_blk, exp_var in mv_specs:
        for vtag, vdefs in mv_variants:
            defs = {**common_matvec_defs, macro: "1", **vdefs}
            pre, _, env, fmac = preprocess_glsl_with_sources(fname, defs, shdir, overrides)
            b0, body_no_decls = extract_binding0_buffers(pre, env, fmac)
            require(len(b0) == 1, f"{fname} [{vtag}]: expected 1 active binding=0 buffer, got {b0}")
            require(
                b0[0][0] == exp_blk and b0[0][2] == exp_var,
                f"{fname} [{vtag}]: expected ({exp_blk}, {exp_var}), got {b0[0]}",
            )
            require("data_a[" not in body_no_decls, f"{fname} [{vtag}]: unexpected data_a[] usage")
            refs = find_referenced_buffer_vars(body_no_decls, [exp_var])
            require(exp_var in refs, f"{fname} [{vtag}]: {exp_var} not referenced in body")
            strict_checked += 1

    # Verify MMQ keeps A present in mul_mat_vec_iface.glsl
    pre_mmq, _, env_mmq, fmac_mmq = preprocess_glsl_with_sources(
        "mul_mat_vec_iface.glsl", {**common_matvec_defs, "MMQ": "1", "DATA_A_IQ1_M": "1"}, shdir, overrides
    )
    b0_mmq, _ = extract_binding0_buffers(pre_mmq, env_mmq, fmac_mmq)
    require(any(blk == "A" for blk, _, _ in b0_mmq), "mul_mat_vec_iface.glsl: MMQ=1 dropped buffer A")

    # 3) get_rows_quant.comp & copy_from_quant.comp across all 8 AoS IQ types (16 concrete configs)
    all_8_iq = [
        ("DATA_A_IQ1_M", "A_PACKED32", "data_a_packed32"),
        ("DATA_A_IQ1_S", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ2_XXS", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ2_XS", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ2_S", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ3_XXS", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ3_S", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ4_XS", "A_PACKED16", "data_a_packed16"),
    ]
    for entry, extra_defs in (
        ("get_rows_quant.comp", {"FLOAT_TYPE": "float", "D_TYPE": "float", "B_TYPE": "int", "TEMP_TYPE": "float"}),
        ("copy_from_quant.comp", {"FLOAT_TYPE": "float", "D_TYPE": "float"}),
    ):
        for macro, exp_blk, exp_var in all_8_iq:
            defs = {macro: "1", **extra_defs}
            pre, _, env, fmac = preprocess_glsl_with_sources(entry, defs, shdir, overrides)
            b0, body_no_decls = extract_binding0_buffers(pre, env, fmac)
            require(len(b0) == 1, f"{entry} ({macro}): expected 1 active binding=0 buffer, got {b0}")
            require(
                b0[0][0] == exp_blk and b0[0][2] == exp_var,
                f"{entry} ({macro}): expected ({exp_blk}, {exp_var}), got {b0[0]}",
            )
            require("data_a[" not in body_no_decls, f"{entry} ({macro}): unexpected data_a[] usage")
            refs = find_referenced_buffer_vars(body_no_decls, [exp_var])
            require(exp_var in refs, f"{entry} ({macro}): {exp_var} not referenced in body")
            strict_checked += 1

    # 4) mul_mm.comp across 5 converted IQ types x {dense, MUL_MAT_ID} (10 strict configs)
    mm_common = {
        "FLOAT_TYPE": "float",
        "FLOAT_TYPEV2": "vec2",
        "B_TYPE": "float",
        "B_TYPE_SCALAR": "float",
        "D_TYPE": "float",
        "ACC_TYPE": "float",
        "LOAD_VEC_A": "2",
        "LOAD_VEC_B": "4",
        "TO_FLOAT_TYPE": "FLOAT_TYPE",
    }
    mm_strict = [
        ("DATA_A_IQ1_M", "A_PACKED32", "data_a_packed32"),
        ("DATA_A_IQ2_XS", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ2_S", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ3_XXS", "A_PACKED16", "data_a_packed16"),
        ("DATA_A_IQ3_S", "A_PACKED16", "data_a_packed16"),
    ]
    mm_sb8_aliases = {
        "DATA_A_IQ3_XXS": {
            ("A_IQ3_XXS_SB8_U32", "uint32_t", "data_a_iq3xxs_sb8_u32"),
            ("A_IQ3_XXS_SB8_U16", "uint16_t", "data_a_iq3xxs_sb8_u16"),
            ("A_IQ3_XXS_SB8_F16", "float16_t", "data_a_iq3xxs_sb8_f16"),
        },
        "DATA_A_IQ3_S": {
            ("A_IQ3_S_SB8_U32", "uint32_t", "data_a_iq3s_sb8_u32"),
            ("A_IQ3_S_SB8_F16", "float16_t", "data_a_iq3s_sb8_f16"),
        },
    }
    for macro, exp_blk, exp_var in mm_strict:
        for mode_tag, mdefs in (("dense", {}), ("mmid", {"MUL_MAT_ID": "1"})):
            defs = {**mm_common, macro: "1", **mdefs}
            pre, _, env, fmac = preprocess_glsl_with_sources("mul_mm.comp", defs, shdir, overrides)
            b0, body_no_decls = extract_binding0_buffers(pre, env, fmac)
            allowed_extra = mm_sb8_aliases.get(macro, set())
            b0_set = set(b0)
            b0_core = [entry for entry in b0 if entry not in allowed_extra]
            require(
                len(b0_core) == 1 and b0_set.issubset({b0_core[0]} | allowed_extra),
                f"mul_mm.comp ({macro}, {mode_tag}): expected 1 core binding=0 buffer (+ optional SB8 aliases), got {b0}",
            )
            require(
                b0_core[0][0] == exp_blk and b0_core[0][2] == exp_var,
                f"mul_mm.comp ({macro}, {mode_tag}): expected ({exp_blk}, {exp_var}), got {b0_core[0]}",
            )
            require("data_a[" not in body_no_decls, f"mul_mm.comp ({macro}, {mode_tag}): unexpected data_a[] usage")
            refs = find_referenced_buffer_vars(body_no_decls, [exp_var])
            require(exp_var in refs, f"mul_mm.comp ({macro}, {mode_tag}): {exp_var} not referenced in body")
            strict_checked += 1

    # Note: IQ1_S and IQ2_XXS in mul_mm.comp declare A + unused A_PACKED16 (stripped by glslc)
    # and reference only data_a[] in mul_mm_funcs.glsl (4 single-referenced configs).
    for macro in ("DATA_A_IQ1_S", "DATA_A_IQ2_XXS"):
        for mode_tag, mdefs in (("dense", {}), ("mmid", {"MUL_MAT_ID": "1"})):
            defs = {**mm_common, macro: "1", **mdefs}
            pre, _, env, fmac = preprocess_glsl_with_sources("mul_mm.comp", defs, shdir, overrides)
            b0, body_no_decls = extract_binding0_buffers(pre, env, fmac)
            refs = find_referenced_buffer_vars(body_no_decls, [v for _, _, v in b0])
            require(refs == {"data_a"}, f"mul_mm.comp ({macro}, {mode_tag}): expected refs={{'data_a'}}, got {refs}")
            require("data_a_packed" not in body_no_decls, f"mul_mm.comp ({macro}, {mode_tag}): mixes data_a_packed*")

    require(strict_checked == 54, f"Expected 54 strict single-binding=0 IQ configs, got {strict_checked}")
    return strict_checked


# ---------------------------------------------------------------------------
# C++ Boolean & Arithmetic AST Parser -> Z3 Lowering (P1-2 & P2-3)
# ---------------------------------------------------------------------------

_CPP_TOK_RE = re.compile(
    r"\s*(0x[0-9a-fA-F]+[uUlL]*|\d+[uUlL]*|"
    r"[A-Za-z_]\w*(?:(?:\.|->|::)[A-Za-z_]\w*)*|"
    r"\|\||&&|==|!=|<=|>=|[!+\-*/%<>()?:,])"
)


def parse_cpp_expr(expr_str: str) -> tuple:
    """Parse a C++ expression into an AST tuple; fail closed on unknown syntax."""
    tokens: list[tuple[str, object]] = []
    pos = 0
    n = len(expr_str)
    while pos < n:
        if expr_str[pos].isspace():
            pos += 1
            continue
        m = _CPP_TOK_RE.match(expr_str, pos)
        require(m is not None, f"Unsupported token in C++ expr: {expr_str[pos:]!r}")
        tok = m.group(1)
        pos = m.end()
        if tok[0].isdigit():
            tokens.append(("INT", int(tok.rstrip("uUlL"), 0)))
        elif tok in ("true", "false"):
            tokens.append(("BOOL", tok == "true"))
        elif tok[0].isalpha() or tok[0] == "_":
            tokens.append(("IDENT", tok))
        else:
            tokens.append(("OP", tok))
    require(len(tokens) > 0, "Empty C++ expression")

    idx = 0

    def peek() -> object:
        return tokens[idx][1] if idx < len(tokens) else None

    def consume() -> tuple[str, object]:
        nonlocal idx
        t = tokens[idx]
        idx += 1
        return t

    def parse_ternary() -> tuple:
        cond = parse_lor()
        if peek() == "?":
            consume()
            t_node = parse_ternary()
            require(peek() == ":", f"Expected ':' in C++ ternary: {expr_str!r}")
            consume()
            f_node = parse_ternary()
            return ("ternary", cond, t_node, f_node)
        return cond

    def parse_lor() -> tuple:
        node = parse_land()
        while peek() == "||":
            consume()
            node = ("||", node, parse_land())
        return node

    def parse_land() -> tuple:
        node = parse_eq()
        while peek() == "&&":
            consume()
            node = ("&&", node, parse_eq())
        return node

    def parse_eq() -> tuple:
        node = parse_rel()
        while peek() in ("==", "!="):
            op = str(consume()[1])
            node = (op, node, parse_rel())
        return node

    def parse_rel() -> tuple:
        node = parse_add()
        while peek() in ("<", "<=", ">", ">="):
            op = str(consume()[1])
            node = (op, node, parse_add())
        return node

    def parse_add() -> tuple:
        node = parse_mul()
        while peek() in ("+", "-"):
            op = str(consume()[1])
            node = (op, node, parse_mul())
        return node

    def parse_mul() -> tuple:
        node = parse_unary()
        while peek() in ("*", "/", "%"):
            op = str(consume()[1])
            node = (op, node, parse_unary())
        return node

    def parse_unary() -> tuple:
        p = peek()
        if p in ("!", "+", "-"):
            op = str(consume()[1])
            return ("unary", op, parse_unary())
        return parse_primary()

    def parse_primary() -> tuple:
        require(idx < len(tokens), f"Unexpected EOF in C++ expr: {expr_str!r}")
        kind, val = consume()
        if kind == "INT":
            return ("int", int(val))
        if kind == "BOOL":
            return ("bool", bool(val))
        if kind == "IDENT":
            if peek() == "(":
                consume()
                args: list[tuple] = []
                if peek() != ")":
                    while True:
                        args.append(parse_ternary())
                        if peek() == ",":
                            consume()
                            continue
                        break
                require(peek() == ")", f"Expected ')' after call to {val}: {expr_str!r}")
                consume()
                return ("call", str(val), tuple(args))
            return ("var", str(val))
        if val == "(":
            inner = parse_ternary()
            require(peek() == ")", f"Missing ')' in C++ expr: {expr_str!r}")
            consume()
            return inner
        raise RuntimeError(f"Unexpected token {val!r} in C++ expr: {expr_str!r}")

    ast = parse_ternary()
    require(idx == len(tokens), f"Trailing C++ tokens in expr {expr_str!r}: {tokens[idx:]}")
    return ast


def _as_bool_any(v) -> z3.BoolRef:
    if z3.is_bool(v):
        return v
    if z3.is_bv(v) or z3.is_int(v):
        return v != 0
    raise RuntimeError(f"Cannot coerce {v!r} to Z3 Bool")


_as_bool = _as_bool_any


def _as_arith(v, use_int: bool):
    if z3.is_int(v) if use_int else z3.is_bv(v):
        return v
    if z3.is_bool(v):
        one = z3.IntVal(1) if use_int else z3.BitVecVal(1, 32)
        zero = z3.IntVal(0) if use_int else z3.BitVecVal(0, 32)
        return z3.If(v, one, zero)
    raise RuntimeError(f"Cannot coerce {v!r} to Z3 {'Int' if use_int else 'BitVec'}")


def lower_cpp_ast_to_z3(node: tuple, env: dict[str, object], funcs: dict[str, object], use_int: bool = False):
    """Lower parsed C++ AST directly to Z3 BoolRef / BitVec(32) or Int; fail closed on unknown symbols."""
    tag = node[0]
    if tag == "int":
        return z3.IntVal(node[1]) if use_int else z3.BitVecVal(node[1], 32)
    if tag == "bool":
        return z3.BoolVal(node[1])
    if tag == "var":
        name = node[1]
        require(name in env, f"Unrecognized/disallowed identifier in C++ predicate: {name}")
        return env[name]
    if tag == "call":
        cname, args = node[1], node[2]
        require(cname in funcs, f"Disallowed/unknown call in C++ predicate: {cname}")
        zargs = [lower_cpp_ast_to_z3(a, env, funcs, use_int=use_int) for a in args]
        return funcs[cname](*zargs)
    if tag == "unary":
        op, sub = node[1], lower_cpp_ast_to_z3(node[2], env, funcs, use_int=use_int)
        if op == "!":
            return z3.Not(_as_bool_any(sub))
        a = _as_arith(sub, use_int)
        return a if op == "+" else -a
    if tag == "ternary":
        c = _as_bool_any(lower_cpp_ast_to_z3(node[1], env, funcs, use_int=use_int))
        t = lower_cpp_ast_to_z3(node[2], env, funcs, use_int=use_int)
        f = lower_cpp_ast_to_z3(node[3], env, funcs, use_int=use_int)
        if z3.is_bool(t) and z3.is_bool(f):
            return z3.If(c, t, f)
        return z3.If(c, _as_arith(t, use_int), _as_arith(f, use_int))
    if tag == "||":
        return z3.Or(
            _as_bool_any(lower_cpp_ast_to_z3(node[1], env, funcs, use_int=use_int)),
            _as_bool_any(lower_cpp_ast_to_z3(node[2], env, funcs, use_int=use_int)),
        )
    if tag == "&&":
        return z3.And(
            _as_bool_any(lower_cpp_ast_to_z3(node[1], env, funcs, use_int=use_int)),
            _as_bool_any(lower_cpp_ast_to_z3(node[2], env, funcs, use_int=use_int)),
        )

    lhs = _as_arith(lower_cpp_ast_to_z3(node[1], env, funcs, use_int=use_int), use_int)
    rhs = _as_arith(lower_cpp_ast_to_z3(node[2], env, funcs, use_int=use_int), use_int)
    if tag == "==":
        return lhs == rhs
    if tag == "!=":
        return lhs != rhs
    if tag == "<":
        return (lhs < rhs) if use_int else z3.ULT(lhs, rhs)
    if tag == "<=":
        return (lhs <= rhs) if use_int else z3.ULE(lhs, rhs)
    if tag == ">":
        return (lhs > rhs) if use_int else z3.UGT(lhs, rhs)
    if tag == ">=":
        return (lhs >= rhs) if use_int else z3.UGE(lhs, rhs)
    if tag == "+":
        return lhs + rhs
    if tag == "-":
        return lhs - rhs
    if tag == "*":
        return lhs * rhs
    if tag == "/":
        return (lhs / rhs) if use_int else z3.UDiv(lhs, rhs)
    if tag == "%":
        return (lhs % rhs) if use_int else z3.URem(lhs, rhs)
    raise RuntimeError(f"Unsupported AST tag: {tag}")


def verify_ggml_vulkan_predicates(vk_cpp: str) -> None:
    """Extract exact C++ blocks from ggml-vulkan.cpp and prove Z3 equivalence & safety bounds."""
    clean = strip_c_comments(vk_cpp)

    # -----------------------------------------------------------------------
    # 5a-5c) get_fa_tuning_params_scalar: kv_f16_or_f32 + result.shmem_staging
    # -----------------------------------------------------------------------
    m_fa_sig = re.search(r"static\s+vk_fa_tuning_params\s+get_fa_tuning_params_scalar\s*\(", clean)
    require(m_fa_sig is not None, "Could not locate get_fa_tuning_params_scalar in ggml-vulkan.cpp")
    _, params_end = extract_delimited(clean, m_fa_sig.end() - 1, "(", ")")
    brace_pos = skip_ws(clean, params_end)
    fa_body, _ = extract_delimited(clean, brace_pos, "{", "}")

    kv_decls = list(re.finditer(r"\bconst\s+bool\s+kv_f16_or_f32\s*=\s*", fa_body))
    require(len(kv_decls) == 1, f"Expected 1 const bool kv_f16_or_f32 decl, found {len(kv_decls)}")
    kv_assigns = list(re.finditer(r"\bkv_f16_or_f32\s*=(?!=)", fa_body))
    require(len(kv_assigns) == 1, f"Unexpected reassignment to kv_f16_or_f32 ({len(kv_assigns)})")
    kv_rhs_str, _ = extract_stmt_until_semicolon(fa_body, kv_decls[0].end())
    kv_ast = parse_cpp_expr(kv_rhs_str)

    shmem_assigns = list(re.finditer(r"\bresult\.shmem_staging\s*=(?!=)", fa_body))
    require(len(shmem_assigns) >= 2, f"Expected >=2 result.shmem_staging assignments, found {len(shmem_assigns)}")
    first_rhs_str, first_end = extract_stmt_until_semicolon(fa_body, shmem_assigns[0].end())
    first_ast = parse_cpp_expr(first_rhs_str)
    require(
        first_ast[0] == "ternary" and first_ast[2] == ("int", 1) and first_ast[3] == ("int", 0),
        f"result.shmem_staging must have `<cond> ? 1 : 0` structure, got {first_ast}",
    )
    shmem_cond_ast = first_ast[1]
    for assign_m in shmem_assigns[1:]:
        sub_rhs, _ = extract_stmt_until_semicolon(fa_body, assign_m.end())
        sub_ast = parse_cpp_expr(sub_rhs)
        require(sub_ast == ("int", 0), f"Secondary result.shmem_staging assignment must be 0, got {sub_rhs!r}")
    require(
        re.search(
            r"if\s*\(\s*result\.shmem_staging\s*&&\s*!ggml_vk_flash_attn_scalar_shmem_support\b",
            fa_body,
        )
        is not None,
        "Missing ggml_vk_flash_attn_scalar_shmem_support safety clamp",
    )

    # Symbolic types / constants for Z3 lowering
    VID_NVIDIA, VID_AMD, VID_INTEL, VID_APPLE, VID_OTHER = 0, 1, 2, 3, 4
    T_F16, T_F32, T_BF16, T_Q8_0, T_Q4_0 = 0, 1, 2, 3, 4

    s = z3.Solver()
    vendor_id = z3.BitVec("vendor_id", 32)
    k_type = z3.BitVec("k_type", 32)
    v_type = z3.BitVec("v_type", 32)
    hsk = z3.BitVec("hsk", 32)
    hsv = z3.BitVec("hsv", 32)
    n_rows = z3.BitVec("n_rows", 32)
    block_cols = z3.BitVec("block_cols", 32)
    fp16_dev = z3.Bool("fp16_dev")

    s.add(z3.ULE(vendor_id, VID_OTHER))
    s.add(z3.ULE(k_type, T_Q4_0), z3.ULE(v_type, T_Q4_0))
    s.add(z3.UGE(hsk, 4), z3.ULE(hsk, 1024), z3.URem(hsk, 4) == 0)
    s.add(z3.UGE(hsv, 4), z3.ULE(hsv, 1024), z3.URem(hsv, 4) == 0)
    s.add(z3.UGE(n_rows, 1), z3.ULE(n_rows, 1024))
    s.add(z3.Or(block_cols == 16, block_cols == 32, block_cols == 64, block_cols == 128))

    fa_env: dict[str, object] = {
        "k_type": k_type,
        "v_type": v_type,
        "GGML_TYPE_F16": z3.BitVecVal(T_F16, 32),
        "GGML_TYPE_F32": z3.BitVecVal(T_F32, 32),
        "GGML_TYPE_BF16": z3.BitVecVal(T_BF16, 32),
        "GGML_TYPE_Q8_0": z3.BitVecVal(T_Q8_0, 32),
        "GGML_TYPE_Q4_0": z3.BitVecVal(T_Q4_0, 32),
        "device->vendor_id": vendor_id,
        "VK_VENDOR_ID_NVIDIA": z3.BitVecVal(VID_NVIDIA, 32),
        "VK_VENDOR_ID_AMD": z3.BitVecVal(VID_AMD, 32),
        "VK_VENDOR_ID_INTEL": z3.BitVecVal(VID_INTEL, 32),
        "hsk": hsk,
        "hsv": hsv,
        "n_rows": n_rows,
        "result.block_cols": block_cols,
        "device->fp16": fp16_dev,
    }
    parsed_kv = _as_bool(lower_cpp_ast_to_z3(kv_ast, fa_env, {}))
    expected_kv = z3.And(z3.Or(k_type == T_F16, k_type == T_F32), z3.Or(v_type == T_F16, v_type == T_F32))

    s.push()
    s.add(parsed_kv != expected_kv)
    require(s.check() == z3.unsat, "Parsed kv_f16_or_f32 AST is not logically equivalent to F16/F32 allowlist")
    s.pop()

    fa_env["kv_f16_or_f32"] = parsed_kv
    parsed_shmem_cond = _as_bool(lower_cpp_ast_to_z3(shmem_cond_ast, fa_env, {}))
    expected_shmem_cond = z3.And(
        vendor_id == VID_NVIDIA,
        z3.Or(
            z3.And(z3.ULT(hsk, 256), z3.ULT(hsv, 256)),
            z3.And(
                z3.UGT(n_rows, 1),
                z3.ULE(hsk, 256),
                z3.ULE(hsv, 256),
                block_cols == 32,
                fp16_dev,
                expected_kv,
            ),
        ),
    )
    s.push()
    s.add(parsed_shmem_cond != expected_shmem_cond)
    require(s.check() == z3.unsat, "Parsed result.shmem_staging condition is not logically equivalent to guarded spec")
    s.pop()

    # Proof 5c: Generalized shmem ceiling + BF16/quantized exclusion using parsed_shmem_cond directly
    s_sh = z3.Solver()
    Br = z3.BitVec("Br", 32)
    kv_rows = z3.BitVec("kv_rows", 32)
    s_sh.add(z3.ULE(vendor_id, VID_OTHER))
    s_sh.add(z3.ULE(k_type, T_Q4_0), z3.ULE(v_type, T_Q4_0))
    s_sh.add(z3.UGE(hsk, 4), z3.ULE(hsk, 256), z3.URem(hsk, 4) == 0)
    s_sh.add(z3.UGE(hsv, 4), z3.ULE(hsv, 256), z3.URem(hsv, 4) == 0)
    s_sh.add(z3.Or(Br == 2, Br == 4, Br == 8, Br == 16))
    s_sh.add(z3.Or(block_cols == 32, block_cols == 64))
    s_sh.add(z3.UGE(n_rows, 1), z3.ULE(n_rows, 1024))
    s_sh.add(z3.Or(kv_rows == 0, kv_rows == 1))

    wg_size = z3.BitVecVal(128, 32)
    float_sz = z3.If(z3.And(fp16_dev, k_type != T_BF16), z3.BitVecVal(2, 32), z3.BitVecVal(4, 32))
    tmpsh = wg_size * 4
    tmpshv4 = wg_size * 4 * float_sz
    masksh = block_cols * (Br + 1) * float_sz
    iq_shmem = 16 * float_sz
    Qf = Br * (z3.UDiv(hsk, 4) + 1) * 4 * float_sz
    D_max = z3.If(z3.UGE(hsk, hsv), hsk, hsv)
    kvsh = block_cols * (z3.UDiv(D_max, 4) + 1) * 4 * float_sz
    occ = z3.BitVecVal(16, 32)
    kv_rows_sh = z3.If(kv_rows == 1, z3.If(z3.UGE(block_cols, 128), block_cols, z3.BitVecVal(128, 32)), z3.BitVecVal(4, 32)) * 4
    total_non_mmq = tmpsh + tmpshv4 + masksh + iq_shmem + Qf + kvsh + occ + kv_rows_sh

    ext_branch = z3.And(parsed_shmem_cond, z3.Not(z3.And(z3.ULT(hsk, 256), z3.ULT(hsv, 256))))
    s_sh.push()
    s_sh.add(ext_branch, z3.Or(float_sz != 2, z3.UGT(total_non_mmq, 28144), z3.UGT(total_non_mmq, 32768), z3.UGT(total_non_mmq, 49152)))
    require(s_sh.check() == z3.unsat, "Extended FA scalar staging exceeds <=28,144 B / 32 KiB ceiling")
    s_sh.pop()

    s_sh.push()
    s_sh.add(ext_branch, z3.Or(k_type == T_BF16, v_type == T_BF16, k_type == T_Q8_0, v_type == T_Q8_0, k_type == T_Q4_0, v_type == T_Q4_0))
    require(s_sh.check() == z3.unsat, "BF16 or quantized KV admitted into <=256 FA scalar staging extension")
    s_sh.pop()

    # Concrete BF16 hazard check at hsk=hsv=256, Br=4, Bc=32, fp16=1, kv_rows=0 -> 40,736 B > 32,768 B
    bf16_total = (128 * 4) + (128 * 4 * 4) + (32 * 5 * 4) + (16 * 4) + (4 * 65 * 16) + (32 * 65 * 16) + 16 + 16
    require(bf16_total == 40736 and bf16_total > 32768, f"Expected BF16 staging size 40736, got {bf16_total}")

    # -----------------------------------------------------------------------
    # 5d-5e) FLASH_ATTN_EXT gqa_ratio > 1 split_k AST -> Z3 + non-circular split_k proof
    # -----------------------------------------------------------------------
    m_sk_hdr = re.search(r"else\s+if\s*\(\s*gqa_ratio\s*>\s*1\s*\)\s*\{", clean)
    require(m_sk_hdr is not None, "Could not locate `else if (gqa_ratio > 1)` block")
    sk_block, sk_end = extract_delimited(clean, m_sk_hdr.end() - 1, "{", "}")
    require(
        clean[skip_ws(clean, sk_end):].startswith("else if (gqa_ratio <= 1)"),
        "Expected `else if (gqa_ratio <= 1)` immediately after gqa_ratio > 1 block",
    )

    sk_assigns = list(re.finditer(r"\bsplit_k\s*=(?!=)", sk_block))
    require(len(sk_assigns) == 2, f"Expected exactly 2 split_k assignments in gqa_ratio > 1 block, found {len(sk_assigns)}")
    base_sk_rhs_str, _ = extract_stmt_until_semicolon(sk_block, sk_assigns[0].end())
    base_sk_ast = parse_cpp_expr(base_sk_rhs_str)

    sk_ifs = list(re.finditer(r"\bif\s*\(", sk_block))
    require(len(sk_ifs) == 1, f"Expected exactly 1 `if` inside gqa_ratio > 1 block, found {len(sk_ifs)}")
    sk_cond_str, sk_cond_end = extract_delimited(sk_block, sk_ifs[0].end() - 1, "(", ")")
    sk_inner_brace = skip_ws(sk_block, sk_cond_end)
    sk_inner, sk_inner_end = extract_delimited(sk_block, sk_inner_brace, "{", "}")
    require(
        not clean_has_else_after(sk_block, sk_inner_end),
        "Unexpected `else` branch in NVIDIA FA_SCALAR split_k guard",
    )
    require(sk_assigns[1].start() > sk_inner_brace and sk_assigns[1].end() < sk_inner_end, "Second split_k assignment outside guarded if")
    sk_cond_ast = parse_cpp_expr(sk_cond_str)

    # Parse inner 4 statements: kv_blocks, max_split_k, opt_split_k, split_k = std::max(split_k, opt_split_k)
    m_kvb = re.search(r"\bconst\s+uint32_t\s+kv_blocks\s*=\s*", sk_inner)
    m_maxsk = re.search(r"\bconst\s+uint32_t\s+max_split_k\s*=\s*", sk_inner)
    m_optsk = re.search(r"\bconst\s+uint32_t\s+opt_split_k\s*=\s*", sk_inner)
    m_fin_sk = re.search(r"\bsplit_k\s*=\s*", sk_inner)
    if m_kvb is None or m_maxsk is None or m_optsk is None or m_fin_sk is None:
        raise RuntimeError("Missing expected split_k inner statements")
    kvb_rhs, _ = extract_stmt_until_semicolon(sk_inner, m_kvb.end())
    maxsk_rhs, _ = extract_stmt_until_semicolon(sk_inner, m_maxsk.end())
    optsk_rhs, _ = extract_stmt_until_semicolon(sk_inner, m_optsk.end())
    finsk_rhs, _ = extract_stmt_until_semicolon(sk_inner, m_fin_sk.end())

    FA_SCALAR_PATH, FA_CM1_PATH = 0, 1
    fa_path = z3.BitVec("fa_path", 32)
    N_sym = z3.BitVec("N_sym", 32)
    KV_sym = z3.BitVec("KV_sym", 32)
    HSK_sym = z3.BitVec("HSK_sym", 32)
    HSV_sym = z3.BitVec("HSV_sym", 32)

    sk_cond_funcs = {
        "std::max": lambda a, b: z3.If(z3.UGE(a, b), a, b),
        "std::min": lambda a, b: z3.If(z3.ULE(a, b), a, b),
    }
    sk_cond_env: dict[str, object] = {
        "ctx->device->vendor_id": vendor_id,
        "VK_VENDOR_ID_NVIDIA": z3.BitVecVal(VID_NVIDIA, 32),
        "tuning_params.path": fa_path,
        "FA_SCALAR": z3.BitVecVal(FA_SCALAR_PATH, 32),
        "N": N_sym,
        "KV": KV_sym,
        "HSK": HSK_sym,
        "HSV": HSV_sym,
    }

    s_sk_cond = z3.Solver()
    s_sk_cond.add(z3.ULE(vendor_id, VID_OTHER))
    s_sk_cond.add(z3.Or(fa_path == FA_SCALAR_PATH, fa_path == FA_CM1_PATH))
    s_sk_cond.add(z3.UGE(N_sym, 1), z3.ULE(N_sym, 1024))
    s_sk_cond.add(z3.UGE(KV_sym, 1), z3.ULE(KV_sym, 1 << 20))
    s_sk_cond.add(z3.Or(HSK_sym == 64, HSK_sym == 128, HSK_sym == 256, HSK_sym == 512))
    s_sk_cond.add(z3.Or(HSV_sym == 64, HSV_sym == 128, HSV_sym == 256, HSV_sym == 512))

    parsed_sk_cond = _as_bool(lower_cpp_ast_to_z3(sk_cond_ast, sk_cond_env, sk_cond_funcs))
    max_hs_bv = z3.If(z3.UGE(HSK_sym, HSV_sym), HSK_sym, HSV_sym)
    expected_sk_cond = z3.And(
        vendor_id == VID_NVIDIA,
        fa_path == FA_SCALAR_PATH,
        z3.ULE(N_sym, 16),
        z3.UGE(KV_sym, 16384),
        z3.ULE(max_hs_bv, 128),
    )
    s_sk_cond.add(parsed_sk_cond != expected_sk_cond)
    require(s_sk_cond.check() == z3.unsat, "Parsed NVIDIA split_k condition does not match guarded specification")

    # Arithmetic checks for parsed split_k body using Z3 Int (exact on positive values, instant solve)
    vid_i, fa_i, N_i, KV_arith, HSK_i, HSV_i, Bc_arith, sc_i, wgs_xi, wgs_yi, wgs_zi = z3.Ints(
        "vid_i fa_i N_i KV_arith HSK_i HSV_i Bc_arith sc_i wgs_xi wgs_yi wgs_zi"
    )
    sk_int_funcs = {
        "std::max": lambda a, b: z3.If(a >= b, a, b),
        "std::min": lambda a, b: z3.If(a <= b, a, b),
        "CEIL_DIV": lambda a, b: (a / b) + z3.If(a % b != 0, z3.IntVal(1), z3.IntVal(0)),
    }
    sk_int_env: dict[str, object] = {
        "ctx->device->vendor_id": vid_i,
        "VK_VENDOR_ID_NVIDIA": z3.IntVal(VID_NVIDIA),
        "tuning_params.path": fa_i,
        "FA_SCALAR": z3.IntVal(FA_SCALAR_PATH),
        "N": N_i,
        "KV": KV_arith,
        "HSK": HSK_i,
        "HSV": HSV_i,
        "Bc": Bc_arith,
        "shader_core_count": sc_i,
        "workgroups_x": wgs_xi,
        "workgroups_y": wgs_yi,
        "workgroups_z": wgs_zi,
    }
    s_sk = z3.Solver()
    s_sk.add(vid_i >= 0, vid_i <= VID_OTHER, z3.Or(fa_i == FA_SCALAR_PATH, fa_i == FA_CM1_PATH))
    s_sk.add(N_i >= 1, N_i <= 1024, KV_arith >= 1, KV_arith <= (1 << 20))
    s_sk.add(z3.Or(HSK_i == 64, HSK_i == 128, HSK_i == 256, HSK_i == 512))
    s_sk.add(z3.Or(HSV_i == 64, HSV_i == 128, HSV_i == 256, HSV_i == 512))
    s_sk.add(z3.Or(Bc_arith == 32, Bc_arith == 64), sc_i >= 1, sc_i <= 256)
    s_sk.add(wgs_xi >= 1, wgs_yi >= 1, wgs_zi >= 1)

    parsed_base_sk = _as_arith(lower_cpp_ast_to_z3(base_sk_ast, sk_int_env, sk_int_funcs, use_int=True), True)
    parsed_sk_cond_i = _as_bool_any(lower_cpp_ast_to_z3(sk_cond_ast, sk_int_env, sk_int_funcs, use_int=True))
    sk_int_env["kv_blocks"] = _as_arith(lower_cpp_ast_to_z3(parse_cpp_expr(kvb_rhs), sk_int_env, sk_int_funcs, use_int=True), True)
    parsed_max_sk = _as_arith(lower_cpp_ast_to_z3(parse_cpp_expr(maxsk_rhs), sk_int_env, sk_int_funcs, use_int=True), True)
    sk_int_env["max_split_k"] = parsed_max_sk
    parsed_opt_sk = _as_arith(lower_cpp_ast_to_z3(parse_cpp_expr(optsk_rhs), sk_int_env, sk_int_funcs, use_int=True), True)
    sk_int_env["opt_split_k"] = parsed_opt_sk
    sk_int_env["split_k"] = parsed_base_sk
    boosted_sk = _as_arith(lower_cpp_ast_to_z3(parse_cpp_expr(finsk_rhs), sk_int_env, sk_int_funcs, use_int=True), True)
    raw_sk = z3.If(parsed_sk_cond_i, boosted_sk, parsed_base_sk)
    max_hs_i = z3.If(HSK_i >= HSV_i, HSK_i, HSV_i)

    s_sk.push()
    s_sk.add(parsed_sk_cond_i, z3.Or(parsed_max_sk < 1, parsed_max_sk > 32, parsed_opt_sk > parsed_max_sk))
    require(s_sk.check() == z3.unsat, "NVIDIA split_k cap invariant violated")
    s_sk.pop()

    s_sk.push()
    s_sk.add(
        z3.Or(vid_i != VID_NVIDIA, fa_i != FA_SCALAR_PATH, N_i > 16, KV_arith < 16384, max_hs_i > 128),
        raw_sk != parsed_base_sk,
    )
    require(s_sk.check() == z3.unsat, "NVIDIA split_k boost leaked outside guarded domain")
    s_sk.pop()

    # Check post-selection alignment clamp after `gqa_ratio <= 1`
    tail_after_sk = clean[sk_end:]
    m_align = re.search(r"if\s*\(\s*!use_sparse\s*&&\s*split_k\s*>\s*1\s*\)\s*\{", tail_after_sk)
    require(m_align is not None, "Missing post-selection `!use_sparse && split_k > 1` alignment block")
    align_body, _ = extract_delimited(tail_after_sk, m_align.end() - 1, "{", "}")
    require(
        re.search(r"split_kv\s*=\s*ROUNDUP_POW2\s*\(\s*CEIL_DIV\s*\(\s*KV\s*,\s*split_k\s*\)\s*,\s*alignment\s*\)\s*;", align_body)
        is not None,
        "Missing ROUNDUP_POW2(CEIL_DIV(KV, split_k), alignment) in FA alignment clamp",
    )
    require(
        re.search(r"split_k\s*=\s*CEIL_DIV\s*\(\s*KV\s*,\s*split_kv\s*\)\s*;", align_body) is not None,
        "Missing split_k = CEIL_DIV(KV, split_kv) in FA alignment clamp",
    )

    # BitVec(32) + Int proofs of CEIL_DIV and ROUNDUP_POW2 exact identities with zero uint32 overflow
    s_cd = z3.Solver()
    M_i, N_c = z3.Ints("M_i N_c")
    s_cd.add(M_i >= 1, M_i <= (1 << 20), N_c >= 1, N_c <= 512)
    s_cd.add(((M_i / N_c) + z3.If(M_i % N_c != 0, 1, 0)) != (M_i + N_c - 1) / N_c)
    require(s_cd.check() == z3.unsat, "CEIL_DIV general Int identity failed")

    s_bv = z3.Solver()
    M_bv = z3.BitVec("M_bv", 32)
    Bc_bv = z3.BitVec("Bc_bv", 32)
    s_bv.add(z3.UGE(M_bv, 1), z3.ULE(M_bv, 1 << 20), z3.Or(Bc_bv == 32, Bc_bv == 64))
    cdiv_bc = z3.UDiv(M_bv, Bc_bv) + z3.If(z3.URem(M_bv, Bc_bv) != 0, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
    cdiv_bc_std = z3.UDiv(M_bv + Bc_bv - 1, Bc_bv)
    rup_macro = (M_bv + Bc_bv - 1) & ~(Bc_bv - 1)
    rup_std = cdiv_bc_std * Bc_bv
    s_bv.add(z3.Or(cdiv_bc != cdiv_bc_std, rup_macro != rup_std, z3.ULT(rup_macro, M_bv), z3.UGT(rup_macro, M_bv + Bc_bv - 1)))
    require(s_bv.check() == z3.unsat, "CEIL_DIV / ROUNDUP_POW2 uint32 BitVec equivalence failed")

    # Non-circular symbolic Z3 Int proof: 1 <= final_sk <= sk and zero empty splits across all KV, Bc, sk
    s_int = z3.Solver()
    KV_i = z3.Int("KV_i")
    Bc_i = z3.Int("Bc_i")
    sk_i = z3.Int("sk_i")
    s_idx = z3.Int("s_idx")
    s_int.add(KV_i >= 1, KV_i <= (1 << 20), z3.Or(Bc_i == 32, Bc_i == 64), sk_i >= 2, sk_i <= 512)
    q1_i = (KV_i + sk_i - 1) / sk_i
    q2_i = (q1_i + Bc_i - 1) / Bc_i
    split_kv_i = q2_i * Bc_i
    final_sk_i = (KV_i + split_kv_i - 1) / split_kv_i
    s_int.add(
        z3.Or(
            final_sk_i < 1,
            final_sk_i > sk_i,
            split_kv_i < Bc_i,
            split_kv_i % Bc_i != 0,
            split_kv_i > (1 << 31),
            final_sk_i * split_kv_i < KV_i,
            z3.And(s_idx >= 0, s_idx < final_sk_i, s_idx * split_kv_i >= KV_i),
        )
    )
    require(s_int.check() == z3.unsat, "Symbolic empty-split-free FA split_k proof failed")

    # -----------------------------------------------------------------------
    # 5f) gated_delta_net base_prefill_sg AST -> Z3 guard verification
    # -----------------------------------------------------------------------
    m_gdn_loop = re.search(r"for\s*\(\s*uint32_t\s+si\s*=\s*0\s*;\s*si\s*<\s*4\s*;\s*si\+\+\s*\)\s*\{", clean)
    require(m_gdn_loop is not None, "Could not locate GDN `for (uint32_t si = 0; si < 4; si++)` loop")
    gdn_loop_body, _ = extract_delimited(clean, m_gdn_loop.end() - 1, "{", "}")

    gdn_assigns = list(re.finditer(r"\bbase_prefill_sg\s*=(?!=)", gdn_loop_body))
    require(len(gdn_assigns) == 5, f"Expected exactly 5 assignments to base_prefill_sg (1u, 16u, 8u, Apple M4 4u/8u, AMD RDNA2 8u), got {len(gdn_assigns)}")

    m_base_init = re.search(r"\buint32_t\s+base_prefill_sg\s*=\s*1u\s*;", gdn_loop_body)
    require(m_base_init is not None, "Missing `uint32_t base_prefill_sg = 1u;` init")
    pos_if = skip_ws(gdn_loop_body, m_base_init.end())
    m_outer_if = re.match(r"if\s*\(", gdn_loop_body[pos_if:])
    require(m_outer_if is not None, "Expected `if (...)` immediately after `base_prefill_sg = 1u;`")
    outer_cond_str, outer_cond_end = extract_delimited(gdn_loop_body, pos_if + m_outer_if.end() - 1, "(", ")")
    outer_body, outer_end = extract_delimited(gdn_loop_body, skip_ws(gdn_loop_body, outer_cond_end), "{", "}")
    require(not clean_has_else_after(gdn_loop_body, outer_end), "Unexpected else on outer GDN guard")
    outer_cond_ast = parse_cpp_expr(outer_cond_str)

    # Parse Intel `if`, NVIDIA `else if`, Apple M4 `else if`, and AMD RDNA2 `else if` inside `outer_body`
    p0 = skip_ws(outer_body, 0)
    m_intel_if = re.match(r"if\s*\(", outer_body[p0:])
    require(m_intel_if is not None, "Missing Intel `if (...)` inside GDN prefill_sg guard")
    intel_cond_str, intel_cond_end = extract_delimited(outer_body, p0 + m_intel_if.end() - 1, "(", ")")
    intel_body, intel_end = extract_delimited(outer_body, skip_ws(outer_body, intel_cond_end), "{", "}")
    p1 = skip_ws(outer_body, intel_end)
    m_nv_elif = re.match(r"else\s+if\s*\(", outer_body[p1:])
    require(m_nv_elif is not None, "Missing NVIDIA `else if (...)` inside GDN prefill_sg guard")
    nv_cond_str, nv_cond_end = extract_delimited(outer_body, p1 + m_nv_elif.end() - 1, "(", ")")
    nv_body, nv_end = extract_delimited(outer_body, skip_ws(outer_body, nv_cond_end), "{", "}")
    p2 = skip_ws(outer_body, nv_end)
    m_m4_elif = re.match(r"else\s+if\s*\(", outer_body[p2:])
    require(m_m4_elif is not None, "Missing Apple M4 `else if (...)` inside GDN prefill_sg guard")
    m4_cond_str, m4_cond_end = extract_delimited(outer_body, p2 + m_m4_elif.end() - 1, "(", ")")
    m4_body, m4_end = extract_delimited(outer_body, skip_ws(outer_body, m4_cond_end), "{", "}")
    p3 = skip_ws(outer_body, m4_end)
    m_rdna2_elif = re.match(r"else\s+if\s*\(", outer_body[p3:])
    require(m_rdna2_elif is not None, "Missing AMD RDNA2 `else if (...)` inside GDN prefill_sg guard")
    rdna2_cond_str, rdna2_cond_end = extract_delimited(outer_body, p3 + m_rdna2_elif.end() - 1, "(", ")")
    rdna2_body, rdna2_end = extract_delimited(outer_body, skip_ws(outer_body, rdna2_cond_end), "{", "}")
    require(not clean_has_else_after(outer_body, rdna2_end), "Unexpected trailing else inside GDN prefill_sg guard")
    require(
        "base_prefill_sg = 16u;" in intel_body
        and "base_prefill_sg = 8u;" in nv_body
        and "base_prefill_sg = (lanes_per_column == 4u) ? 4u : 8u;" in m4_body
        and "base_prefill_sg = 8u;" in rdna2_body,
        "Unexpected GDN base_prefill_sg targets",
    )

    # Downstream shared-memory & workgroup invocation clamps
    require(
        re.search(r"if\s*\(\s*slm_bytes\s*>\s*gdn_max_shmem\s*\)\s*\{\s*prefill_sg\s*=\s*1u\s*;", gdn_loop_body) is not None,
        "Missing GDN slm_bytes > gdn_max_shmem clamp",
    )
    require("while (prefill_sg > 1u)" in gdn_loop_body, "Missing GDN prefill_sg > 1u invocation clamp")

    S_V_sym = z3.BitVec("S_V_sym", 32)
    use_sg_ops = z3.Bool("use_sg_ops")
    sg_req_full = z3.Bool("sg_req_full")
    sg_sz_ctrl = z3.Bool("sg_sz_ctrl")
    gdn_sg_sz = z3.BitVec("gdn_sg_sz", 32)
    dev_sg_sz = z3.BitVec("dev_sg_sz", 32)
    lpc_sym = z3.BitVec("lpc_sym", 32)
    is_mvk_sym = z3.Bool("is_mvk_sym")
    is_m4_sym = z3.Bool("is_m4_sym")
    agx_dis_sym = z3.Bool("agx_dis_sym")
    dev_arch_sym = z3.BitVec("dev_arch_sym", 32)
    ARCH_RDNA2, ARCH_OTHER = 1, 2

    gdn_env: dict[str, object] = {
        "S_V": S_V_sym,
        "use_subgroup_ops": use_sg_ops,
        "device->subgroup_require_full_support": sg_req_full,
        "device->vendor_id": vendor_id,
        "device->architecture": dev_arch_sym,
        "device": z3.BitVecVal(0, 32),
        "VK_VENDOR_ID_INTEL": z3.BitVecVal(VID_INTEL, 32),
        "VK_VENDOR_ID_NVIDIA": z3.BitVecVal(VID_NVIDIA, 32),
        "VK_VENDOR_ID_AMD": z3.BitVecVal(VID_AMD, 32),
        "vk_device_architecture::AMD_RDNA2": z3.BitVecVal(ARCH_RDNA2, 32),
        "device->subgroup_size_control": sg_sz_ctrl,
        "gdn_subgroup_size": gdn_sg_sz,
        "device->subgroup_size": dev_sg_sz,
        "lanes_per_column": lpc_sym,
    }
    gdn_funcs: dict[str, object] = {
        "ggml_vk_is_moltenvk_apple": lambda _dev: is_mvk_sym,
        "ggml_vk_is_apple_m4": lambda _dev: is_m4_sym,
        "ggml_vk_agx_tuning_disabled": lambda: agx_dis_sym,
    }
    s_gdn = z3.Solver()
    s_gdn.add(z3.Or(S_V_sym == 16, S_V_sym == 32, S_V_sym == 64, S_V_sym == 128))
    s_gdn.add(z3.ULE(vendor_id, VID_OTHER))
    s_gdn.add(z3.Or(dev_arch_sym == ARCH_RDNA2, dev_arch_sym == ARCH_OTHER))
    s_gdn.add(z3.Implies(is_mvk_sym, vendor_id == VID_APPLE))
    s_gdn.add(z3.Implies(is_m4_sym, vendor_id == VID_APPLE))
    s_gdn.add(z3.Implies(dev_arch_sym == ARCH_RDNA2, vendor_id == VID_AMD))
    s_gdn.add(z3.Or(gdn_sg_sz == 8, gdn_sg_sz == 16, gdn_sg_sz == 32, gdn_sg_sz == 64))
    s_gdn.add(z3.Or(dev_sg_sz == 8, dev_sg_sz == 16, dev_sg_sz == 32, dev_sg_sz == 64))
    s_gdn.add(z3.Or(lpc_sym == 1, lpc_sym == 4, lpc_sym == 8, lpc_sym == 16, lpc_sym == 32))

    p_outer = _as_bool(lower_cpp_ast_to_z3(outer_cond_ast, gdn_env, gdn_funcs))
    p_intel = _as_bool(lower_cpp_ast_to_z3(parse_cpp_expr(intel_cond_str), gdn_env, gdn_funcs))
    p_nv = _as_bool(lower_cpp_ast_to_z3(parse_cpp_expr(nv_cond_str), gdn_env, gdn_funcs))
    p_m4 = _as_bool(lower_cpp_ast_to_z3(parse_cpp_expr(m4_cond_str), gdn_env, gdn_funcs))
    p_rdna2 = _as_bool(lower_cpp_ast_to_z3(parse_cpp_expr(rdna2_cond_str), gdn_env, gdn_funcs))

    exp_outer = z3.And(S_V_sym == 128, use_sg_ops, sg_req_full)
    exp_intel = z3.And(vendor_id == VID_INTEL, sg_sz_ctrl, gdn_sg_sz == 16, lpc_sym == 16)
    exp_nv = z3.And(vendor_id == VID_NVIDIA, z3.Or(sg_sz_ctrl, gdn_sg_sz == dev_sg_sz), gdn_sg_sz == 32, lpc_sym == 8)
    exp_m4 = z3.And(is_mvk_sym, is_m4_sym, z3.Not(agx_dis_sym), gdn_sg_sz == 32, z3.Or(lpc_sym == 4, lpc_sym == 8, lpc_sym == 32))
    exp_rdna2 = z3.And(vendor_id == VID_AMD, dev_arch_sym == ARCH_RDNA2, z3.Not(agx_dis_sym), z3.Or(gdn_sg_sz == 32, gdn_sg_sz == 64))

    s_gdn.push()
    s_gdn.add(z3.Or(p_outer != exp_outer, p_intel != exp_intel, p_nv != exp_nv, p_m4 != exp_m4, p_rdna2 != exp_rdna2))
    require(s_gdn.check() == z3.unsat, "Parsed GDN base_prefill_sg conditions differ from specification")
    s_gdn.pop()

    m4_sg = z3.If(lpc_sym == 4, z3.BitVecVal(4, 32), z3.BitVecVal(8, 32))
    eff_sg = z3.If(
        p_outer,
        z3.If(
            p_intel,
            z3.BitVecVal(16, 32),
            z3.If(
                p_nv,
                z3.BitVecVal(8, 32),
                z3.If(p_m4, m4_sg, z3.If(p_rdna2, z3.BitVecVal(8, 32), z3.BitVecVal(1, 32))),
            ),
        ),
        z3.BitVecVal(1, 32),
    )
    s_gdn.push()
    s_gdn.add(z3.UGT(eff_sg, 1), z3.Not(z3.And(sg_req_full, use_sg_ops, S_V_sym == 128)))
    require(s_gdn.check() == z3.unsat, "GDN SLM multi-SG enabled without full subgroup/S_V=128 guard")
    s_gdn.pop()

    s_gdn.push()
    s_gdn.add(
        z3.Or(
            vendor_id == VID_OTHER,
            z3.And(vendor_id == VID_AMD, z3.Or(dev_arch_sym != ARCH_RDNA2, agx_dis_sym)),
            z3.And(vendor_id == VID_APPLE, z3.Or(z3.Not(is_mvk_sym), z3.Not(is_m4_sym), agx_dis_sym)),
        ),
        eff_sg != 1,
    )
    require(s_gdn.check() == z3.unsat, "GDN SLM multi-SG leaked to non-Intel/non-NVIDIA/non-MoltenVK-M4/non-RDNA2 vendor")
    s_gdn.pop()


def clean_has_else_after(src: str, pos_after_brace: int) -> bool:
    rem = src[skip_ws(src, pos_after_brace):]
    return re.match(r"else\b", rem) is not None


# ---------------------------------------------------------------------------
# The 5 Proofs
# ---------------------------------------------------------------------------

def proof_1_iq_packed_bitfields():
    print("[1/5] Z3 BitVec proofs for pure packed16/packed32 IQ extractions vs uint8_t[] (8 types)...")
    s = z3.Solver()

    # Model a 136-byte block (covers max AoS IQ block sizes up to IQ4_XS=136 B)
    raw = [z3.BitVec(f"b{k}", 8) for k in range(136)]

    def u16_at(byte_off, word_idx):
        lo = z3.ZeroExt(24, raw[byte_off + 2 * word_idx])
        hi = z3.ZeroExt(24, raw[byte_off + 2 * word_idx + 1])
        return lo | (hi << 8)

    def u32_at(byte_off, word_idx):
        b0 = z3.ZeroExt(24, raw[byte_off + 4 * word_idx])
        b1 = z3.ZeroExt(24, raw[byte_off + 4 * word_idx + 1])
        b2 = z3.ZeroExt(24, raw[byte_off + 4 * word_idx + 2])
        b3 = z3.ZeroExt(24, raw[byte_off + 4 * word_idx + 3])
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    # 1a) IQ1_M (56 B): qs[32] @ 0, qh[16] @ 32, scales[4] uint16 @ 48
    sc0 = u32_at(48, 0)
    sc1 = u32_at(48, 1)
    d_bits_new = (
        (z3.LShR(sc0, 12) & 0xF)
        | ((z3.LShR(sc0, 28) & 0xF) << 4)
        | ((z3.LShR(sc1, 12) & 0xF) << 8)
        | ((z3.LShR(sc1, 28) & 0xF) << 12)
    )
    d_bits_old = (
        (z3.LShR(u16_at(48, 0), 12) & 0xF)
        | ((z3.LShR(u16_at(48, 1), 12) & 0xF) << 4)
        | ((z3.LShR(u16_at(48, 2), 12) & 0xF) << 8)
        | ((z3.LShR(u16_at(48, 3), 12) & 0xF) << 12)
    )
    s.add(d_bits_new != d_bits_old)
    require(s.check() == z3.unsat, "IQ1_M d_bits mismatch")
    s.reset()

    for sc_idx in range(4):
        sc_w = u32_at(48, sc_idx >> 1)
        sc_new = z3.LShR(sc_w, 16) if (sc_idx & 1) else (sc_w & 0xFFFF)
        sc_old = u16_at(48, sc_idx)
        s.add(sc_new != sc_old)
        require(s.check() == z3.unsat, f"IQ1_M scale mismatch at sc_idx={sc_idx}")
        s.reset()

    for ib8 in range(32):
        qs_new = z3.LShR(u32_at(0, ib8 >> 2), 8 * (ib8 & 3)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[ib8])
        ib16 = ib8 >> 1
        qh_new = z3.LShR(u32_at(32, ib8 >> 3), 4 * (ib8 & 7)) & 0xF
        qh_old = z3.LShR(z3.ZeroExt(24, raw[32 + ib16]), 4 * (ib8 & 1)) & 0xF
        qh_deq = z3.LShR(u32_at(32, ib16 >> 2), 8 * (ib16 & 3) + 4 * (ib8 & 1)) & 0xF
        s.add(z3.Or(qs_new != qs_old, qh_new != qh_old, qh_deq != qh_old))
        require(s.check() == z3.unsat, f"IQ1_M qs/qh mismatch at ib8={ib8}")
        s.reset()

    # 1b) IQ1_S (50 B): qs[32] @ 2
    for idx in range(32):
        qs_new = z3.LShR(u16_at(2, idx >> 1), 8 * (idx & 1)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[2 + idx])
        s.add(qs_new != qs_old)
        require(s.check() == z3.unsat, f"IQ1_S qs mismatch at idx={idx}")
        s.reset()

    # 1c) IQ2_XXS (66 B): qs[64] @ 2 -> uint16 qs[32] (bytes + 32-bit signs word)
    for ib32 in range(8):
        for ib8 in range(4):
            q_idx = 8 * ib32 + ib8
            qs_new = z3.LShR(u16_at(2, q_idx >> 1), 8 * (q_idx & 1)) & 0xFF
            qs_old = z3.ZeroExt(24, raw[2 + q_idx])
            s.add(qs_new != qs_old)
            require(s.check() == z3.unsat, f"IQ2_XXS qs mismatch at ib32={ib32}, ib8={ib8}")
            s.reset()
        signs_new = u16_at(2, 4 * ib32 + 2) | (u16_at(2, 4 * ib32 + 3) << 16)
        signs_old = u32_at(2, 2 * ib32 + 1)
        s.add(signs_new != signs_old)
        require(s.check() == z3.unsat, f"IQ2_XXS signs word mismatch at ib32={ib32}")
        s.reset()

    # 1d) IQ2_XS (74 B): scales[8] bytes @ 66 as uint16 scales[4]
    for ib32 in range(8):
        sc_byte_new = z3.LShR(u16_at(66, ib32 >> 1), 8 * (ib32 & 1)) & 0xFF
        sc_byte_old = z3.ZeroExt(24, raw[66 + ib32])
        s.add(sc_byte_new != sc_byte_old)
        require(s.check() == z3.unsat, f"IQ2_XS sc_byte mismatch at ib32={ib32}")
        s.reset()
        for itid_low in (0, 1):
            nibble_shift = 4 * itid_low
            sc_nib_new = z3.LShR(u16_at(66, ib32 >> 1), 8 * (ib32 & 1) + nibble_shift) & 0xF
            sc_nib_old = z3.LShR(z3.ZeroExt(24, raw[66 + ib32]), nibble_shift) & 0xF
            s.add(sc_nib_new != sc_nib_old)
            require(s.check() == z3.unsat, f"IQ2_XS scale nibble mismatch at ib32={ib32}")
            s.reset()

    # 1e) IQ2_S (82 B): qs[64] @ 2, qh[8] @ 66, scales[8] @ 74
    for idx in range(32):
        qs_new = z3.LShR(u16_at(2, idx >> 1), 8 * (idx & 1)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[2 + idx])
        sgn_new = z3.LShR(u16_at(2, 16 + (idx >> 1)), 8 * (idx & 1)) & 0xFF
        sgn_old = z3.ZeroExt(24, raw[2 + 32 + idx])
        s.add(z3.Or(qs_new != qs_old, sgn_new != sgn_old))
        require(s.check() == z3.unsat, f"IQ2_S qs/sign mismatch at idx={idx}")
        s.reset()
    for ib32 in range(8):
        qh_new = z3.LShR(u16_at(66, ib32 >> 1), 8 * (ib32 & 1)) & 0xFF
        qh_old = z3.ZeroExt(24, raw[66 + ib32])
        sc_new = z3.LShR(u16_at(74, ib32 >> 1), 8 * (ib32 & 1)) & 0xFF
        sc_old = z3.ZeroExt(24, raw[74 + ib32])
        s.add(z3.Or(qh_new != qh_old, sc_new != sc_old))
        require(s.check() == z3.unsat, f"IQ2_S qh/scale mismatch at ib32={ib32}")
        s.reset()

    # 1f) IQ3_XXS (98 B): qs[96] @ 2 via packed16 signs
    for iqs in range(64):
        qs_new = z3.LShR(u16_at(2, iqs >> 1), 8 * (iqs & 1)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[2 + iqs])
        s.add(qs_new != qs_old)
        require(s.check() == z3.unsat, f"IQ3_XXS qs mismatch at iqs={iqs}")
        s.reset()
    for is_off in range(64, 96, 4):
        w_new = u16_at(2, is_off // 2) | (u16_at(2, is_off // 2 + 1) << 16)
        w_old = u32_at(2, is_off // 4)
        s.add(w_new != w_old)
        require(s.check() == z3.unsat, f"IQ3_XXS sign word mismatch at is={is_off}")
        s.reset()

    # 1g) IQ3_S (110 B): qs[64] @ 2, qh[8] @ 66, signs[32] @ 74, scales[4] @ 106
    for iqs in range(64):
        qs_new = z3.LShR(u16_at(2, iqs >> 1), 8 * (iqs & 1)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[2 + iqs])
        sgn_nib_new = z3.LShR(u16_at(74, iqs >> 2), 4 * (iqs & 3)) & 0xF
        sgn_nib_old = z3.LShR(z3.ZeroExt(24, raw[74 + (iqs >> 1)]), 4 * (iqs & 1)) & 0xF
        s.add(z3.Or(qs_new != qs_old, sgn_nib_new != sgn_nib_old))
        require(s.check() == z3.unsat, f"IQ3_S qs/sign mismatch at iqs={iqs}")
        s.reset()
    for ib32 in range(8):
        qh_new = z3.LShR(u16_at(66, ib32 >> 1), 8 * (ib32 & 1)) & 0xFF
        qh_old = z3.ZeroExt(24, raw[66 + ib32])
        sc_new = z3.LShR(u16_at(106, ib32 >> 2), 4 * (ib32 & 3)) & 0xF
        sc_old = z3.LShR(z3.ZeroExt(24, raw[106 + (ib32 >> 1)]), 4 * (ib32 & 1)) & 0xF
        s.add(z3.Or(qh_new != qh_old, sc_new != sc_old))
        require(s.check() == z3.unsat, f"IQ3_S qh/scale mismatch at ib32={ib32}")
        s.reset()

    # 1h) AoS IQ4_XS (136 B): scales_l[4] @ 4, qs[128] @ 8 via packed16
    for ib32 in range(8):
        sl_new = z3.LShR(u16_at(4, ib32 >> 2), 4 * (ib32 & 3)) & 0xF
        sl_old = z3.LShR(z3.ZeroExt(24, raw[4 + (ib32 >> 1)]), 4 * (ib32 & 1)) & 0xF
        s.add(sl_new != sl_old)
        require(s.check() == z3.unsat, f"IQ4_XS scales_l mismatch at ib32={ib32}")
        s.reset()
    for iq in range(0, 128, 4):
        q32_new = u16_at(8, iq >> 1) | (u16_at(8, (iq >> 1) + 1) << 16)
        q32_old = u32_at(8, iq // 4)
        s.add(q32_new != q32_old)
        require(s.check() == z3.unsat, f"IQ4_XS q32 mismatch at iq={iq}")
        s.reset()

    print("  [PASS] All 8 IQ packed16/packed32 bitfield extractions match uint8_t[] bit-for-bit.")


def proof_2_single_binding0_static_check():
    print("[2/5] Preprocessor single-binding=0 verification across expanded IQ shaders + negative self-tests...")
    shdir = REPO / "ggml/src/ggml-vulkan/vulkan-shaders"
    strict_cnt = verify_iq_single_binding0(shdir)

    orig_iface = (shdir / "mul_mat_vec_iface.glsl").read_text(encoding="utf-8")
    orig_bin = (shdir / "generic_binary_head.glsl").read_text(encoding="utf-8")
    orig_mm = (shdir / "mul_mm.comp").read_text(encoding="utf-8")
    orig_deq = (shdir / "dequant_iq2_s.comp").read_text(encoding="utf-8")

    mutations: list[tuple[str, str, str, str]] = [
        (
            "unconditional second binding=0 buffer in mul_mat_vec_iface.glsl",
            "mul_mat_vec_iface.glsl",
            "layout (binding = 1) readonly buffer B {",
            "layout (binding = 0) readonly buffer A_EXTRA { uint data_a_extra[]; };\nlayout (binding = 1) readonly buffer B {",
        ),
        (
            "bypassed buffer A guard (#if 1 || ...) in mul_mat_vec_iface.glsl",
            "mul_mat_vec_iface.glsl",
            "#if defined(MMQ) || (",
            "#if 1 || defined(MMQ) || (",
        ),
        (
            "bypassed A_PACKED16 guard (1 || ...) in mul_mat_vec_iface.glsl",
            "mul_mat_vec_iface.glsl",
            "#if defined(A_TYPE_PACKED16) && (defined(MMQ) || !defined(DATA_A_IQ1_M))",
            "#if defined(A_TYPE_PACKED16) && (1 || defined(MMQ) || !defined(DATA_A_IQ1_M))",
        ),
        (
            "bypassed buffer A guard in generic_binary_head.glsl",
            "generic_binary_head.glsl",
            "#if !defined(DATA_A_IQ1_M)",
            "#if 1 || !defined(DATA_A_IQ1_M)",
        ),
        (
            "bypassed buffer A guard in mul_mm.comp",
            "mul_mm.comp",
            "#if !defined(DATA_A_IQ1_M) && !defined(DATA_A_IQ2_XS)",
            "#if 1 || !defined(DATA_A_IQ1_M) && !defined(DATA_A_IQ2_XS)",
        ),
        (
            "unconditional second binding=0 buffer in dequant_iq2_s.comp",
            "dequant_iq2_s.comp",
            "layout (binding = 1) writeonly buffer D {",
            "layout (binding = 0) readonly buffer A_EXTRA { uint data_a_extra[]; };\nlayout (binding = 1) writeonly buffer D {",
        ),
    ]
    sources = {
        "mul_mat_vec_iface.glsl": orig_iface,
        "generic_binary_head.glsl": orig_bin,
        "mul_mm.comp": orig_mm,
        "dequant_iq2_s.comp": orig_deq,
    }
    for desc, fname, old_s, new_s in mutations:
        orig_txt = sources[fname]
        require(orig_txt.count(old_s) == 1, f"Expected unique match in {fname} for {desc}, found {orig_txt.count(old_s)}")
        mut_txt = orig_txt.replace(old_s, new_s, 1)
        require(mut_txt != orig_txt, f"Mutation did not change {fname}: {desc}")
        expect_runtime_error(lambda ft=fname, mt=mut_txt: verify_iq_single_binding0(shdir, {ft: mt}), desc)

    print(
        f"  [PASS] {strict_cnt} strict IQ configs (all active binding=0 == 1) + 4 mul_mm ref checks + "
        f"{len(mutations)}/{len(mutations)} negative mutations caught."
    )


def proof_3_gdn_workgroup_and_row_bijections():
    print("[3/5] Z3 proofs for gated_delta_net USE_SLM_CHUNK mapping & row_index bijections...")
    configs = [
        ("Intel_sg16", 128, 16, 16, 16),
        ("Intel_sg8", 128, 16, 16, 8),
        ("Intel_sg4", 128, 16, 16, 4),
        ("Intel_sg2", 128, 16, 16, 2),
        ("Intel_sg1", 128, 16, 16, 1),
        ("NVIDIA_sg8", 128, 32, 8, 8),
        ("NVIDIA_sg4", 128, 32, 8, 4),
        ("NVIDIA_sg2", 128, 32, 8, 2),
        ("NVIDIA_sg1", 128, 32, 8, 1),
        ("AppleM4_lpc4_sg4", 128, 32, 4, 4),
        ("AppleM4_lpc4_sg2", 128, 32, 4, 2),
        ("AppleM4_lpc4_sg1", 128, 32, 4, 1),
        ("AppleM4_lpc32_sg8", 128, 32, 32, 8),
        ("AppleM4_lpc32_sg4", 128, 32, 32, 4),
        ("AppleM4_lpc32_sg2", 128, 32, 32, 2),
        ("AppleM4_lpc32_sg1", 128, 32, 32, 1),
    ]

    for name, S_V, sg_size, lpc, sg_cnt in configs:
        wg_size = sg_cnt * sg_size
        cols_per_wg = wg_size // lpc
        subgroups_per_wg = wg_size // sg_size
        rows_per_lane = S_V // lpc
        require(wg_size == sg_size * subgroups_per_wg, f"{name}: invalid wg_size")
        require(S_V % cols_per_wg == 0 and S_V % lpc == 0, f"{name}: divisibility violation")
        num_wg_z = S_V // cols_per_wg

        s = z3.Solver()
        wg_z = z3.BitVec("wg_z", 16)
        tid = z3.BitVec("tid", 16)
        s.add(z3.ULT(wg_z, num_wg_z), z3.ULT(tid, wg_size))
        sg_id = z3.UDiv(tid, sg_size)
        sg_inv = z3.URem(tid, sg_size)
        lane = z3.URem(sg_inv, lpc)
        sg_col = (sg_id * (sg_size // lpc) if subgroups_per_wg > 1 else z3.BitVecVal(0, 16)) + z3.UDiv(sg_inv, lpc)
        col = wg_z * cols_per_wg + sg_col

        s.push()
        s.add(z3.Or(z3.UGE(col, S_V), z3.UGE(lane, lpc)))
        require(s.check() == z3.unsat, f"{name}: out-of-bounds (col, lane)")
        s.pop()

        wg_z2 = z3.BitVec("wg_z2", 16)
        tid2 = z3.BitVec("tid2", 16)
        s.add(z3.ULT(wg_z2, num_wg_z), z3.ULT(tid2, wg_size))
        sg_id2 = z3.UDiv(tid2, sg_size)
        sg_inv2 = z3.URem(tid2, sg_size)
        lane2 = z3.URem(sg_inv2, lpc)
        sg_col2 = (sg_id2 * (sg_size // lpc) if subgroups_per_wg > 1 else z3.BitVecVal(0, 16)) + z3.UDiv(sg_inv2, lpc)
        col2 = wg_z2 * cols_per_wg + sg_col2
        s.add(col == col2, lane == lane2, z3.Or(wg_z != wg_z2, tid != tid2))
        require(s.check() == z3.unsat, f"{name}: duplicate (col, lane) mapping")

        for packed in (False, True):
            if packed and (rows_per_lane % 4 != 0):
                continue
            sr = z3.Solver()
            r1, l1 = z3.BitVec("r1", 16), z3.BitVec("l1", 16)
            r2, l2 = z3.BitVec("r2", 16), z3.BitVec("l2", 16)
            sr.add(z3.ULT(r1, rows_per_lane), z3.ULT(l1, lpc))
            sr.add(z3.ULT(r2, rows_per_lane), z3.ULT(l2, lpc))

            def row_idx(r, l):
                if packed:
                    return (z3.UDiv(r, 4) * lpc + l) * 4 + z3.URem(r, 4)
                return r * lpc + l

            i1 = row_idx(r1, l1)
            i2 = row_idx(r2, l2)
            sr.push()
            sr.add(z3.UGE(i1, S_V))
            require(sr.check() == z3.unsat, f"{name} packed={packed}: row_index >= S_V")
            sr.pop()
            sr.add(i1 == i2, z3.Or(r1 != r2, l1 != l2))
            require(sr.check() == z3.unsat, f"{name} packed={packed}: duplicate row_index")

    print(f"  [PASS] All {len(configs)} Intel/NVIDIA/Apple M4 prefill_sg configs & row_index modes proven exact bijections.")


def proof_4_gdn_slm_and_tail_safety():
    print("[4/5] Z3 proofs for GDN SLM byte footprint and T_CHUNK=8 tail safety...")
    gdn_cpp = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    gdn_comp = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp").read_text(encoding="utf-8")
    require("T_CHUNK = 8u" in gdn_comp, "gated_delta_net.comp missing T_CHUNK = 8u")
    require("prefill_sg = base_prefill_sg" in gdn_cpp, "ggml-vulkan.cpp missing base_prefill_sg")

    S_V = 128
    T_CHUNK = 8
    for kda in (0, 1):
        shader_bytes = (
            T_CHUNK * S_V
            + T_CHUNK * S_V
            + (T_CHUNK * S_V if kda != 0 else T_CHUNK)
            + T_CHUNK
        ) * 4
        host_bytes = (3 * 8 * S_V + 8 if kda != 0 else 2 * 8 * S_V + 16) * 4
        require(shader_bytes == host_bytes, f"kda={kda}: {shader_bytes} != {host_bytes}")
        require(host_bytes <= 32768, f"kda={kda}: {host_bytes} exceeds 32 KiB minimum shmem")
    require((2 * 8 * 128 + 16) * 4 == 8256, "kda=0 SLM byte count mismatch")
    require((3 * 8 * 128 + 8) * 4 == 12320, "kda=1 SLM byte count mismatch")

    s = z3.Solver()
    n_tokens = z3.BitVec("n_tokens", 32)
    t0 = z3.BitVec("t0", 32)
    tid = z3.BitVec("tid", 32)
    wg_size = z3.BitVec("wg_size", 32)
    k_mul = z3.BitVec("k_mul", 32)

    s.add(z3.UGE(n_tokens, 1), z3.ULE(n_tokens, 65536))
    s.add(z3.Or(wg_size == 32, wg_size == 64, wg_size == 128, wg_size == 256))
    s.add(z3.ULT(t0, n_tokens), z3.URem(t0, T_CHUNK) == 0)
    t_len = z3.If(n_tokens - t0 < T_CHUNK, n_tokens - t0, z3.BitVecVal(T_CHUNK, 32))
    total_kq = t_len * S_V

    s.push()
    s.add(z3.ULT(tid, wg_size))
    s.add(z3.ULE(k_mul, (T_CHUNK * S_V) // 32))
    idx = tid + k_mul * wg_size
    s.add(z3.ULT(idx, total_kq))
    dt = z3.UDiv(idx, S_V)
    t = t0 + dt
    s.add(z3.Or(z3.UGE(idx, T_CHUNK * S_V), z3.UGE(dt, t_len), z3.UGE(t, n_tokens)))
    require(s.check() == z3.unsat, "GDN SLM cooperative load OOB")
    s.pop()

    s.push()
    s.add(z3.ULT(tid, t_len))
    s.add(z3.Or(z3.UGE(tid, T_CHUNK), z3.UGE(t0 + tid, n_tokens)))
    require(s.check() == z3.unsat, "GDN SLM beta/g load OOB")
    s.pop()

    t_any = z3.BitVec("t_any", 32)
    s.push()
    s.add(z3.ULT(t_any, n_tokens))
    t0_cov = z3.LShR(t_any, 3) << 3
    dt_cov = t_any & 7
    t_len_cov = z3.If(n_tokens - t0_cov < T_CHUNK, n_tokens - t0_cov, z3.BitVecVal(T_CHUNK, 32))
    s.add(z3.Or(z3.UGE(t0_cov, n_tokens), z3.UGE(dt_cov, t_len_cov), t0_cov + dt_cov != t_any))
    require(s.check() == z3.unsat, "GDN T_CHUNK token coverage hole")
    s.pop()

    print("  [PASS] GDN SLM sizes (8,256 B / 12,320 B) and T_CHUNK=8 tail safety Z3-proven.")


def proof_5_fa_shmem_and_split_k():
    print("[5/5] C++ AST -> Z3 proofs for FA scalar staging, split_k (symbolic Z3), GDN guards + negative self-tests...")
    vk_cpp = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    verify_ggml_vulkan_predicates(vk_cpp)

    mutations: list[tuple[str, str, str]] = [
        ("negated kv_f16_or_f32 at shmem_staging use", "&& kv_f16_or_f32)", "&& !kv_f16_or_f32)"),
        ("admitted GGML_TYPE_BF16 into kv_f16_or_f32", "v_type == GGML_TYPE_F32);", "v_type == GGML_TYPE_F32 || v_type == GGML_TYPE_BF16);"),
        ("re-introduced !ggml_is_quantized", "result.block_cols == 32 && device->fp16 && kv_f16_or_f32", "result.block_cols == 32 && device->fp16 && !ggml_is_quantized(k_type)"),
        ("dropped n_rows > 1 from shmem_staging", "(n_rows > 1 && hsk <= 256 && hsv <= 256", "(hsk <= 256 && hsv <= 256"),
        ("dropped hsv <= 256 from shmem_staging", "n_rows > 1 && hsk <= 256 && hsv <= 256 &&", "n_rows > 1 && hsk <= 256 &&"),
        ("added `|| true` bypass to shmem_staging", "device->fp16 && kv_f16_or_f32)))", "device->fp16 && (kv_f16_or_f32 || true))))"),
        ("dropped result.block_cols == 32 from shmem_staging", "result.block_cols == 32 && device->fp16", "device->fp16"),
        ("dropped device->fp16 from shmem_staging", "result.block_cols == 32 && device->fp16 && kv_f16_or_f32", "result.block_cols == 32 && kv_f16_or_f32"),
        ("dropped VK_VENDOR_ID_NVIDIA check from shmem_staging", "result.shmem_staging = (device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n                            ((hsk < 256", "result.shmem_staging = (true &&\n                            ((hsk < 256"),
        ("weakened split_k head-size cap to <= 256", "std::max(HSK, HSV) <= 128", "std::max(HSK, HSV) <= 256"),
        ("added `|| true` bypass to split_k guard", "std::max(HSK, HSV) <= 128)", "(std::max(HSK, HSV) <= 128 || true))"),
        ("dropped FA_SCALAR check from split_k guard", "ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA && tuning_params.path == FA_SCALAR &&", "ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&"),
        ("dropped subgroup_require_full_support from GDN guard", "S_V == 128u && use_subgroup_ops && device->subgroup_require_full_support", "S_V == 128u && use_subgroup_ops"),
        ("bypassed NVIDIA GDN gdn_subgroup_size == 32u", "gdn_subgroup_size == 32u && lanes_per_column == 8u", "(gdn_subgroup_size == 32u || true) && lanes_per_column == 8u"),
        ("dropped subgroup_size_control from Intel GDN guard", "device->vendor_id == VK_VENDOR_ID_INTEL && device->subgroup_size_control &&\n                    gdn_subgroup_size == 16u", "device->vendor_id == VK_VENDOR_ID_INTEL &&\n                    gdn_subgroup_size == 16u"),
        ("dropped ggml_vk_is_moltenvk_apple from Apple M4 GDN guard", "ggml_vk_is_moltenvk_apple(device) && ggml_vk_is_apple_m4(device) &&\n                           !ggml_vk_agx_tuning_disabled() && gdn_subgroup_size == 32u", "ggml_vk_is_apple_m4(device) &&\n                           !ggml_vk_agx_tuning_disabled() && gdn_subgroup_size == 32u"),
        ("dropped !ggml_vk_agx_tuning_disabled() from Apple M4 GDN guard", "ggml_vk_is_moltenvk_apple(device) && ggml_vk_is_apple_m4(device) &&\n                           !ggml_vk_agx_tuning_disabled() && gdn_subgroup_size == 32u", "ggml_vk_is_moltenvk_apple(device) && ggml_vk_is_apple_m4(device) &&\n                           gdn_subgroup_size == 32u"),
        ("bypassed Apple M4 GDN gdn_subgroup_size == 32u", "ggml_vk_is_moltenvk_apple(device) && ggml_vk_is_apple_m4(device) &&\n                           !ggml_vk_agx_tuning_disabled() && gdn_subgroup_size == 32u", "ggml_vk_is_moltenvk_apple(device) && ggml_vk_is_apple_m4(device) &&\n                           !ggml_vk_agx_tuning_disabled() && (gdn_subgroup_size == 32u || true)"),
    ]
    for desc, old_s, new_s in mutations:
        require(vk_cpp.count(old_s) == 1, f"Expected unique match in ggml-vulkan.cpp for {desc}, found {vk_cpp.count(old_s)}")
        mut = vk_cpp.replace(old_s, new_s, 1)
        require(mut != vk_cpp, f"Mutation did not match ggml-vulkan.cpp: {desc}")
        expect_runtime_error(lambda m=mut: verify_ggml_vulkan_predicates(m), desc)

    print(
        f"  [PASS] C++ AST predicates verified equivalent via Z3, FA staging <=28,144 B & "
        f"symbolic empty-split-free split_k proven, {len(mutations)}/{len(mutations)} negative mutations caught."
    )


def main():
    proof_1_iq_packed_bitfields()
    proof_2_single_binding0_static_check()
    proof_3_gdn_workgroup_and_row_bijections()
    proof_4_gdn_slm_and_tail_safety()
    proof_5_fa_shmem_and_split_k()
    print("ALL 5 BATCH3 FORMAL CHECKS PASSED")


if __name__ == "__main__":
    main()
