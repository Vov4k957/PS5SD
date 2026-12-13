# Optional APR read benchmark

Use the normal server mode. Include a regular file of at least 32 MiB in the installed title, preferably 512 MiB or larger. Existing packaged data can be used without duplication. For a file named bench.bin at the title root, add this line to /data/PS5SD/env.txt and start PS5SD.

    PS5SD_APR_TEST=/app0/bench.bin

Remove the line to disable the test. The benchmark runs before server startup and releases its temporary 18 MiB of direct memory. The benchmark is independent of the weight reader below.

Look for APRTEST in /data/PS5SD/app.log. Require the byte comparison OK line before using results. Four distinct ranges are sampled with the first reader alternating in ABBA order. Each block is read by both methods into separate buffers. First and second passes refer to order within each pair. The OS may already have cached some data. Neither pass guarantees a cold read. Timings exclude allocation, clearing and verification, include synchronous waits, and do not measure Vulkan copies or generation speed. Do not compare results from different storage devices.

## V3 packaged weights

Put a model in the title's models/ directory under its original name. Keep the preset in /data/PS5SD/presets. For relative model arguments the preset resolver checks /app0/models first, then the configured model directory. Absolute paths are unchanged. Only packaged files get accelerated. No bench.bin or PS5SD_APR_TEST is needed for normal use.

PS5SD_APR=0 in /data/PS5SD/env.txt selects pread for the same packaged file after restart. Remove it or set PS5SD_APR=1 for APR. Compare the same preset and seed. Look for APRLOAD open, first page OK, fetched and copied totals in /data/PS5SD/app.log. A fallback message means normal reads took over. The first page check covers 16 KiB, not the entire model.

The regular non-mapped, non-ZIP tensor loader uses an 8 MiB direct read window and 2 MiB command pool per active reader (default one). Reads use a copy to the loader destination. Small files below 8 MiB and unaligned final pages use pread. A failed wait disables new APR readers and retains the uncertain DMA buffers until exit. Keep writable models and downloads outside the package.
