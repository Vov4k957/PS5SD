# Optional APR read benchmark

Use the normal server mode. Include a regular file of at least 32 MiB in the installed title, preferably 512 MiB or larger. Existing packaged data can be used without duplication. For a file named bench.bin at the title root, add this line to /data/PS5SD/env.txt and start PS5SD.

    PS5SD_APR_TEST=/app0/bench.bin

Remove the line to disable the test. The benchmark runs before server startup and releases its temporary 18 MiB of direct memory. There is no change to the model loader.

Look for APRTEST in /data/PS5SD/app.log. Require the byte comparison OK line before using results. Four distinct ranges are sampled with the first reader alternating in ABBA order. Each block is read by both methods into separate buffers. First and second passes refer to order within each pair. The OS may already have cached some data. Neither pass guarantees a cold read. Timings exclude allocation, clearing and verification, include synchronous waits, and do not measure Vulkan copies or generation speed. Do not compare results from different storage devices.
