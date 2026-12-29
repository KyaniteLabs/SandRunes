# Identifying a SandRunes server

Read `engine.name` on `/v1/models`, `/models` or `/props`. The value is
`sandrune`. The OpenAI-compatible model entries also carry the engine object.
The legacy `owned_by` field remains `llamacpp` for compatibility.

The version comes from the package version unless the build specifies
`SANDRUNES_BUILD_VERSION`. An explicit CMake setting takes precedence over the
environment. Builds without package metadata or an override report `unknown`.
The `build` and `build_id` fields identify the build number and revision, or
the source manifest digest supplied by the packager. Treat these as labels.

## Discovery and native drafts

Both `/.well-known/oecp` and `/v1/oecp/capabilities` serve the same HTTP
document. HTTP advertises level 0. In router mode there may be no loaded model.
The in-process `oecp_get_capabilities_json()` document describes a single
engine and also advertises level 1 because it implements native sessions,
verification and rollback. Its exactness fields apply to that engine.
Clients should negotiate levels separately for each transport.

Compare HTTP `models[i].tokenizer` with native `tokenizer` for the same GGUF.
Probe version 1 tokenizes `OECP_VOCAB_PROBE_V1` with special-token parsing on
and no added tokens. Encode the following as little-endian unsigned 32-bit
integers in order.

1. Vocabulary size.
2. EOS count, then the sorted EOS token IDs.
3. Probe count, then the probe token IDs in their original order.

Interpret the first eight bytes of the SHA-256 digest as a little-endian
integer. Format it as `0x` followed by 16 lowercase hex digits. A missing
fingerprint cannot establish compatibility.

Check the model's `capabilities.native_speculation` before attaching an
external drafter. Match `spec_mechanisms` by exact mechanism name, such as
`draft-dflash2`. The `draft_sources` list groups mechanisms by family, so
DFlash2 appears there as `dflash`. Bare `dflash2` is not an alias.

A successful Unix socket `OECP_UDS_OP_PING` response has status `OECP_OK`
and zero payload bytes. Match the request ID and inspect the status in the
frame header. Do not wait for an echo.

## Saved sequence files, version 5

Use the native state API for restoration. These files use native binary
representations and depend on the model, cache policy and layer layout.
Sequence files start with three 4-byte unsigned fields (magic, version 5,
token count), followed by that many 4-byte token IDs and the memory payload.
Raw sequence memory has no file header. Full sessions use a different header
(version 12). Do not treat either format as an upstream version 4 sequence.

For a hybrid model the payload contains attention, recurrent state and then
the optional indexer, in that order. A single-kind memory writes only its own
section. The following fields distinguish the SandRunes layout.

1. **Attention.** A cache with a v3 binding starts with the 4-byte marker
   `0x33564c4b` and 32 binding bytes. The 4-byte stream count follows. Each
   stream begins with a 4-byte cell count. Empty streams end there. After
   the cell metadata of a nonempty stream come four 4-byte unsigned values
   (`v_trans`, layer count, `n_rot_k`, `n_rot_v`), then exactly 32 bytes of
   `state_policy_fp`, without a length prefix. The K records precede the V
   records. Reject a policy or binding mismatch before reading tensor data.
2. **Recurrent state.** A 4-byte cell count precedes the cell metadata.
   With replay enabled each cell also carries a 4-byte `rs_pend` after its
   sequence IDs. The 4-byte `s_trans` and 4-byte layer count follow. Each
   stored R layer has a 4-byte type, an 8-byte row size and the rows for
   the selected cells. For a layer with PLE history, read an additional
   unsigned 8-byte `p_size_row` and exactly `cell_count * p_size_row` bytes
   immediately after that layer's R rows. There is no PLE type or presence
   byte. The S records follow all R and PLE records.
3. **Indexer.** If the model has an indexer, a complete additional KV cache
   follows the recurrent section. It uses the attention layout above with
   its own counts and policy. It has no separate length prefix or presence
   byte. Use the model topology to determine whether this suffix exists.

The writers are in [llama-kv-cache.cpp](../../src/llama-kv-cache.cpp),
[llama-memory-recurrent.cpp](../../src/llama-memory-recurrent.cpp) and
[llama-memory-hybrid-idx.cpp](../../src/llama-memory-hybrid-idx.cpp).

On `LFM3`, `state_write` hits a sliding-window attention (SWA) pruning boundary
at `ctx=1536 -> 1537` (`+1` token past `2 * size_swa = 1536`). State drift stays
`0.0` at `ctx=1536`, then jumps to `0.206754` on CUDA at `ctx=1537` (`0.242099` at
CUDA `ctx=2048`) and `0.458205` on CPU at `ctx=2048`. In-memory and file-serialized comparisons match
across backends (`d_mem == d_file`), so the divergence comes from the SWA-pruning
boundary rather than serialization format or backend math.

## Credits and protocol parity

SandRunes implements `OECP-1.0`, `XKV1`, `OCXL`/`cxl_shm`, and `LayerSplice`
interoperability based on [Joshua Warren (`@joshuaswarren`)'s NeuralSplice](https://github.com/joshuaswarren/neuralsplice)
(Apache-2.0). Full project acknowledgments are in [NOTICE](../../NOTICE) and
[HARDWARE.md](HARDWARE.md#credits-and-ai-disclosure).

HTTP L0 (`tools/server/server-context.cpp`) reports `hardware.accelerator_kind`
and `hardware.device_name` from the active loaded model device (falling back to
`"server"` / `"sandrune"` when no model device is active). Both HTTP L0 and
native UDS L1 (`src/llama-oecp.cpp`) report `rollback_exact: false` when
`rollback_strategy` is `"checkpoint_replay"` on recurrent or hybrid models, and
`true` for `"native_truncate"`.
