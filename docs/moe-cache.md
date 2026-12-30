# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-host-mib N` | host RAM tier in MiB between the cache and the model files, split among the GPUs like the cache (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |

`--moe-cache-host-mib` adds an LRU tier in pinned host memory between the cache and the model files, for models that do not fit in RAM. Use it with `--moe-cache-mib` or `--moe-cache-fit`. It is allocated in chunks of up to 512 MiB, in pageable memory when pinning fails, and cut to the chunks that could be allocated. A miss of the cache that the tier holds is uploaded from it without a read of the model files. A miss of both is read from the mmap'd experts into a slot of the tier, and uploaded from there. Layers whose experts are already in pinned memory (`-lm none`, `-lm mlock`, `-lm dio`) or all fit in the cache do not use the tier. Large batches (prompt processing) use the tier too: an expert that the tier has is uploaded from it, an expert that is read from the model files gets an unused slot of the tier, or else the slot of an expert that the cache also has. Large batches replace no other expert. The CPU share reads the mmap'd experts. With the tier on, the misses of the cache go through it; the opt-in `SANDRUNE_MOE_PREFETCH` uploads and the Tier-2 host-RAM block cache (`SANDRUNE_MOE_RAM_CACHE_MIB`) are unchanged and bypass it.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`, but not when they are mmap'd (the default). The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

When the model does not fit in RAM, experts that are not in the page cache are read from disk when uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below disk speed, and faults from multiple threads wait on the file page-cache lock. When the mmap'd host experts exceed 1.2 times the available memory (the smaller of available RAM and the cgroup limit), the MoE cache reads them with direct I/O (`O_DIRECT` on Linux, unbuffered overlapped reads on Windows) on 8 threads into a ring of pinned slots (32 slots of 2 MiB, 64 MiB per GPU), and uploads each slot as soon as its read lands so reads overlap device transfers. This covers device-cache misses, host-tier misses (`--moe-cache-host-mib`), `SANDRUNE_MOE_PREFETCH=1` uploads, and large-batch prompt-processing uploads for mmap'd experts (the Tier-2 RAM block cache `SANDRUNE_MOE_RAM_CACHE_MIB` keeps its own path). Closer to the RAM limit, the page cache still holds most experts used in decode, so mmap stays faster there. Set `LLAMA_MOE_CACHE_DIRECT_IO=0` to force mmap reads or `LLAMA_MOE_CACHE_DIRECT_IO=1` to force direct I/O regardless of model size.

## Picking the arguments

`--moe-cache-fit` picks the arguments from the free memory and the CPUs when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | If the model fits with the margin of `--fit-target`, all experts stay on the device. On a single shared-memory GPU with unlocked mmap, fit looks for the smallest CPU prefix (`-ncmoe N`) that leaves the remaining experts on the GPU with a zero-size MoE cache, falling back to `-cmoe` with a zero-size cache when only the non-expert weights and mapped reserve fit, or leaving arguments unchanged when the model does not fit without its experts either. Explicit placement and cache settings take precedence |
| `--ubatch-size`, `--batch-size` | A prompt uploads the experts that it uses once per ubatch, so a larger ubatch is faster, and its compute buffers take memory from the cache. `--batch-size` (at most 2048) when its compute buffers take at most a quarter of the memory left for the cache, else 1024 by the same test. A given `--batch-size` is kept and limits the ubatch. With a given `--moe-cache-mib`: the largest of these that leaves the margin of `--fit-target` on every device with that cache in place. The ubatch of a draft or MTP context does not grow with it, unless `--spec-draft-n-ubatch` is given: that context has no MoE cache, so it uploads no experts per ubatch, and its larger compute buffers would take memory from the cache of the main context |
| `--load-mode` | `none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM: the host experts are in pinned memory, which the device uploads at the full speed of the link. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count. On an integrated GPU, where the experts and the cache share the RAM: `mmap`, when the host weights and 4 GiB more do not fit in the available RAM, or when loading them leaves less than 512 MiB, or less than a given `--moe-cache-mib`, for the cache |
| `--moe-cache-cpu-share` | not picked, it stays 0 unless you give it: whether the CPU helps with the misses depends on the machine. While the cache holds less than half of the host experts during generation, the log names the script below, which measures it. Not on an integrated GPU, and not when the host experts do not fit in the available RAM |
| `--threads`, `--threads-batch` | lowered to the number of CPUs minus 2, if they are higher, a `--moe-cache-cpu-share` is given and the host experts are pinned |
| `--moe-cache-host-mib` | Fit picks a host tier only for unlocked mmap (including `-lm auto` when it uses mmap) on GPUs with their own memory (not on integrated GPUs or Apple Silicon) when the host weights and buffers leave less than 4 GiB free. The tier gets the RAM left after the other host weights, host buffers, a 4 GiB reserve and, in `llama-server`, the prompt cache limit (`--cache-ram`, 8 GiB by default). A given size is kept and counts against the device cache budget on an integrated GPU or Apple Silicon. The log says when the experts are pinned or the RAM is short for the tier |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. On an integrated GPU, host weights and buffers also use the device budget. On shared-memory GPUs, including Apple Silicon Metal, fit reserves up to 4 GiB for resident pages of experts in an unlocked mapping. With several devices, the cache splits its size by `--tensor-split` or by their free memory. Fit picks the largest size that leaves the margin on each device |

Sandrune's serve recipe planner estimates `partial_ncmoe` from the model's
layer count and the shared RAM budget. The recipe passes `--moe-cache-fit
--load-mode mmap` so the native fitter can select the prefix using measured
layer sizes. Serve autoconfiguration enables `SANDRUNE_MOE_PREFETCH` only
when it emits a positive cache size with CPU expert placement.

The CPU share is not measured when the model is loaded: the best value is higher when the RAM is fast against the link to the device, lower when it is slow, and 0 on some machines. The script below measures it, with the lookup on the host.

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.
