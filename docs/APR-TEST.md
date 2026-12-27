# Optional APR read benchmark

Use the normal server mode. Include a regular file of at least 32 MiB in the installed title, preferably 512 MiB or larger. Existing packaged data can be used without duplication. For a file named bench.bin at the title root, add this line to /data/PS5SD/env.txt and start PS5SD.

    PS5SD_APR_TEST=/app0/bench.bin

Remove the line to disable the test. The benchmark runs before server startup and releases its temporary 18 MiB of direct memory. The benchmark is independent of the weight reader below.

Look for APRTEST in /data/PS5SD/app.log. Require the byte comparison OK line before using results. Four distinct ranges are sampled with the first reader alternating in ABBA order. Each block is read by both methods into separate buffers. First and second passes refer to order within each pair. The OS may already have cached some data. Neither pass guarantees a cold read. Timings exclude allocation, clearing and verification, include synchronous waits, and do not measure Vulkan copies or generation speed. Do not compare results from different storage devices.

## V3 packaged weights

Put a model in the title's models/ directory under its original name. Keep the preset in /data/PS5SD/presets. For relative model arguments the preset resolver checks /app0/models first, then the configured model directory. Absolute paths are unchanged. Only packaged files get accelerated. No bench.bin or PS5SD_APR_TEST is needed for normal use.

PS5SD_APR=0 in /data/PS5SD/env.txt selects pread for the same packaged file after restart. Remove it or set PS5SD_APR=1 for APR. Compare the same preset and seed. Look for APRLOAD open, first page OK, fetched and copied totals in /data/PS5SD/app.log. A fallback message means normal reads took over. The first page check covers 16 KiB, not the entire model.

The regular non-mapped, non-ZIP tensor loader uses an 8 MiB direct read window and 2 MiB command pool per active reader (default one). Reads use a copy to the loader destination. Small files below 8 MiB and unaligned final pages use pread. A failed wait disables new APR readers and retains the uncertain DMA buffers until exit. Keep writable models and downloads outside the package.

## V4 experimental loader and compute options

Use /data/PS5SD/env.txt and restart between runs. Keep the preset, seed, resolution and number of steps fixed. Start with only prefetch enabled. Compare cold and warm runs separately. Do not infer end-to-end speed from the raw benchmark.

- PS5SD_APR_PREFETCH=1 (default) submits one block ahead after half of the current window is requested. 18 MiB per active reader including commands. If allocation or speculative submission fails, continue synchronously. Set 0 for V3 timing. APRLOAD reports submitted reads and useful hits.
- PS5SD_APR_UMA=1 writes large, unchanged tensor pieces through the coherent mapped Vulkan pointer when available. It avoids the loader staging vector and backend upload for those pieces. APR still targets isolated memory, then copies once to the mapping. No DMA into live Vulkan allocations.
- PS5SD_APR_CACHE_MIB=32 keeps up to four recently used windows from immutable packaged files across loads. Defaults to zero, rounded down to 8 MiB blocks, maximum 128 MiB. The first demand read still verifies a page. Watch cache_hits and memory pressure.
- GGML_VK_RDNA2_MATVEC=1 selects 2/4 row multipliers. GGML_VK_RM_STDQ and GGML_VK_RM_KQ can override with 1, 2 or 4.
- GGML_VK_EARLY_SUBMIT=1 starts an early batch on eligible asynchronous Vulkan graphs so remaining recording can overlap execution. It does not prerecord a separate scheduler graph.
- PS5SD_STREAM_EMBED=1 is for packaged Qwen3 4096-wide Q8_0 token tables in GGUF for conditioning only. It gathers distinct token rows by pread and uses a compact get_rows table. Do not enable for tied output heads, embedding LoRAs or text generation. Verify APRLOAD token rows in the log. Disable on errors or quality changes.

All options except prefetch default off. PS5SD_APR=0 disables the APR reader, not the independent encoder and Vulkan controls.

For per-image counters, missing-segment hints, wait failures and a map of the
actual weight reads, see [Klein measurements](KLEIN-PERF.md).
