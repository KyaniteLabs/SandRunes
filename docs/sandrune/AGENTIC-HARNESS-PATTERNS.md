# Agentic Harness Patterns (v0.10.3)

SandRunes v0.10.3 ships a compact, fail-closed set of agentic harness primitives adapted from durable-session and source-attributed trajectory architectures, plus zero-token System-1 decision routing and verified skill compilation.

## 1. Durable Append-Only Sessions (`tools/sandrune/session_store.py`)

- Storage: `~/.local/share/sandrune/sessions/<session_id>.jsonl` (`0700` directory, `0600` files, `O_NOFOLLOW`, `fcntl.flock` write locking).
- Every event carries a monotonic `seq`, UTC timestamp, `event_type`, redacted `payload`, and explicit `source` tag: `user`, `assistant`, `router`, `systemone`, `model:thinking`, `sandbox:sr`, `mcp`, or `receipt`.
- HTTP API (exposed by both `ui_server.py` and `mesh_router.py`):
  - `GET /api/sessions`: list resumable sessions with title, latest `seq`, and source tags.
  - `GET /api/sessions/<id>?after_seq=N`: cursor-based event resume across browser reload, CLI reconnect, or mobile handoff.
  - `POST /api/sessions/<id>/events`: append a validated, redacted trajectory event (fail-closed peer & same-origin checks).
- CLI continuity: `sandrunes chat --session <id>` persists multi-turn interactions directly to the same JSONL store.

## 2. Two-Role Capability Pairing (`sandrunes pair`)

- `sandrunes pair --host <lan-or-tailnet-host> --port <port> --role chat|admin [--token <tok>] [--name <label>]` emits a `sandrunes://pair?...` URI scoped to two roles:
  - `chat`: inference and session resume only.
  - `admin`: full node/router control.
- Consumed identically by `POST /api/peers` (`pairing_uri`), the Web GUI `"Add Tailnet / LAN peer"` drawer, iPhone/iPad (`parseAndAddPairingURI`), and Android (`parsePairingUri`).

## 3. Source-Attributed Trajectory Drawer

- The Web GUI renders a collapsible `TRAJECTORY RECEIPT` drawer on assistant turns showing routing target (`local`, `auto`, or peer name), thinking-trace presence, and executed `sr.*` / `mcp.*` step count.
- On mobile, completed remote assistant turns pass `reasoningContent` into the collapsible `<THINKING TRACE>` view alongside live token streaming previews.

## 4. Zero-Token System-1 Decision Routing (`POST /v1/systemone`)

- Router and Code Mode (`sr.systemone`) expose `POST /v1/systemone` for structured classification, routing, and binary gating with `usage.output_tokens == 0`, avoiding generative token overhead for deterministic control decisions.

## 5. Fail-Closed MCP Preconditions & Verified `@swm_skill` Compilation

- **MCP Preconditions (`tools/sandrune/mcp_bridge.py`):** `call_mcp_tool(..., expected_state_hash=..., current_state=...)` computes a canonical SHA-256 hash (`compute_state_hash`) and raises `PreconditionFailedError` before any RPC exchange whenever observed state drifts.
- **Symbolic World Model Skills (`tools/sandrune/code_mode.py`):** `@swm_skill` compiles repeatable sandbox routines behind `SWMSkillRegistry` with three gates:
  1. **MDL Compression Gate:** promoted skill definition must compress recorded execution traces.
  2. **Counterfactual Gate:** precondition must accept positive states and reject negative states.
  3. **Postcondition Auto-Quarantine:** first postcondition violation raises `SWMPostconditionError` and immediately transitions the skill to `quarantined`.
