# Measuring FLUX.2 Klein on PS5

The first target is **Klein 9B BF16**, its **Qwen3-8B Q8_0** text encoder and the
matching VAE. Keep weights, math, sampler, steps, resolution, guidance and seed
unchanged. Report Klein 4B separately. The new switches have no PS5 measurements yet.

## Package and baseline

Keep every component in the installed title. See [the package layout](PKG-LIBRARY.md).
For the comparison tools and the disk conditioning cache, seal the **final**
title tree on the PC. Use the directory containing eboot.bin, models/ and loras/.
Both library directories must exist. No file is fetched or converted.

Use the [explicit three-file binding](PKG-LIBRARY.md#bundled-flux2-klein-9b-bf16)
when creating the distilled 9B preset from a new title. The commands below
also work for manually prepared presets and retain an existing binding.

    python3 scripts/pkg-inventory.py --seal path/to/PPSA99576
    python3 scripts/pkg-inventory.py path/to/PPSA99576

The second command recomputes the hashes. Run it immediately before making the PKG.
It must pass on exactly the tree that will be packaged. Any change to the executable
or weights, even a same-size replacement, requires a new seal. The title checks file
membership and sizes against the packaged inventory. This avoids rereading every
weight at startup. Use this cache only with a verified immutable package.

The existing console settings file is `/data/PS5SD/env.txt`. Use one setting per line.
Preserve existing unrelated options. A measured baseline needs these two lines.

    PS5SD_PERF=1
    PS5SD_PKG_ONLY=1

Retain the selected preset and the existing server-args.txt for both arms. Record
the PS5 model, console software, package identity and cooling conditions with the
recordings. Keep preview and concurrent work the same. Change one option at a time.
New switches default to off. Remove a line or set it to 0 and restart to revert it.

| Option for B (1 unless noted) | Work attempted | Evidence in a finished image job |
| --- | --- | --- |
| PS5SD_GGUF_BUFFERED | Consume short GGUF metadata values in the existing stream buffer during cold discovery | load_counters.gguf_buffered_skips |
| PS5SD_LOAD_WAKE | Join silent reloads directly and wake the progress thread as soon as the last reader finishes | load_wake_groups |
| PS5SD_APR_SEGMENT | Reuse a reader, merge adjacent pages for this load, start the next missing disk span during the current graph segment | apr_hint_hits |
| PS5SD_APR_REUSE_ID | Keep a resolved file ID and size with the pooled segment reader for the identical mounted path | apr_id_reuses |
| PS5SD_APR_CACHE_MIB | Retain verified package windows in 8 MiB slots, 8 to 128 MiB total | apr_cache_hits and lower apr_bytes |
| PS5SD_PHASE_MEMORY | Prefer eviction outside this graph and farthest next use, including the next denoising pass. Release idle caches under pressure | evicted_blocks |
| PS5SD_APR_UMA_SMALL | Reuse the coherent mapping path for small, plain, byte-identical tensors. Keep PS5SD_APR_UMA=1 in both arms | uma_small_bytes |
| PS5SD_KLEIN_ROWS | Group adjacent row misses and keep 256 unconverted Q8_0 rows in the encoder. Keep PS5SD_STREAM_EMBED=1 in both arms | te_rows_avoided |
| PS5SD_KLEIN_TE | Stop constructing unreachable text blocks after the last requested activation, only for the exact 9, 18, 27 layout | te_unused_layers |
| PS5SD_KLEIN_CONDITION | Look up one sealed text conditioning tensor after an in-memory miss | disk_condition_hits |
| PS5SD_PHOTO_CACHE | Retain one identical input and raw reference VAE result, within 32 MiB | photo_hits |
| GGML_VK_EARLY_SUBMIT | Existing optional Vulkan switch. Count an actual early submission decision | vk_early_submits |

For GGUF_BUFFERED use only the cold scenario. Metadata strings and scalar
values up to 256 bytes use the existing stream buffer. Larger skips keep a
single seek. The tensor payload and all model arithmetic remain unchanged.
Compare gguf_scan_us, gguf_seeks, gguf_buffered_skips and gguf_skipped_bytes
in load_counters. The first load includes discovery while registering the
preset and reading the initial arguments. Start A and B with the same preset
files already installed, or both with the preset absent. Only compare equal
scan counts and skipped byte totals. A text encoder stripped of most metadata
may see little benefit.

For LOAD_WAKE compare load_join_tail_us, the time after the last reader completes
until its caller has joined all workers. The baseline polls at 10 or 200 ms intervals.
Actual delays depend on the file groups. Compare load_counters for startup separately
from counters for each image.

Keep APR, prefetch and the single ordered loader active for the segment experiment.
Disable mmap for those weights. Segment hints require actual segmented disk residency.
Only one speculative read can be in flight on a reader. Its two 8 MiB data windows
and command area remain owned until the wait succeeds. A failed wait disables further
APR opens and quarantines the affected reader until title exit. The ordinary descriptor
path handles ineligible files, read failures and a final partial page.

For APR_REUSE_ID enable PS5SD_APR_SEGMENT=1 on both sides. A previously
verified idle reader or a matching pending hint can supply the ID and size.
The binding ends when the reader is discarded or the model is unloaded.
A different path, a size mismatch or a disabled reader cannot take this path.
Demand opens keep fstat and the first-page comparison with pread. Compare
apr_resolves, apr_id_reuses, apr_resolve_us, apr_page_checks and apr_verify_us.
The comparison requires the same delivered bytes and page checks. The number
of avoided resolutions must match the new counter. No extra data cache is
allocated.

For PS5SD_APR_CACHE_MIB use 0 in A. Set the size in B and include it as
`"cache_mib": 8` (or another multiple of 8 up to 128) in the recording.
This cache is off by default. Fractional, out-of-range and malformed sizes
leave it disabled. It competes for memory with the model.
It can serve the first window on reopening the same immutable package file.
A matching hint needs no new transfer. Demand still verifies the first page
against the newly opened descriptor, including a cache hit. After a trim or
eviction the next demand goes through the reader again. Require the same
delivered bytes and page checks, at least one hit, and fewer APR bytes
in each pair. A streaming workload can have no useful reuse.

For the Qwen3-8B row path, each original Q8_0 row occupies 4352 bytes. The
256-slot cache protects rows requested by this prompt before reading new ones.
Rows sharing a low byte can coexist. Each run of at most 16 adjacent missing
rows becomes one read range. A prompt larger than the cache still uses the
normal compact table for its remaining rows. The cache and its scratch area
hold at most 272 rows (1156 KiB). Neither the lookup order in the compact
table nor the original quantized bytes change.

- `te_unique_rows` counts requests after token deduplication in each lookup.
- `te_row_hits` counts rows served without reading any bytes.
- `te_read_ranges` counts logical reads. A short read may require more than
  one system call to fill the range.
- `te_rows_avoided` is unique rows minus read ranges. Subtract hits from that
  value to isolate adjacent-row batching on cold or warm runs.
- `te_read_bytes` must be equal to `4352 × (te_unique_rows − te_row_hits)`.
  The comparison checks the byte count in both arms before accepting a gain.

The text shortcut avoids graph construction only. It may have little impact when the
graph already prunes unreachable nodes. `photo_saved_us` records the previous encoder
cost. Measure any actual gain separately. The photo cache checks the post-resize
float bits, shape, VAE instance, loader revision, threads, tiling and wrap settings.
Sampling and all random draws still run. The cache is volatile and dropped on model
or adapter change.

The optional `/data/PS5SD/klein-condition.bin` contains **prompt-derived data**. This
single entry holds at most 64 MiB of float values. The key covers the package,
arguments, tuning, text and conditioning fields. Only a plain positive Klein prompt
with no reference, LoRA, custom embedding or generation extension qualifies. The
record carries its dimensions and checksum. A miss or invalid record runs the usual
encoder. Disable the switch and remove the file while the title is closed to forget it.

## Reference input before the worker starts

Patch 0102 passes the parsed image request to the parameter reader. The reader
borrows the original Base64 string while decoding the attachment. The job still
owns the decoded pixels. The image decoder, VAE and sampling settings are unchanged.

To isolate this change, compare two otherwise identical builds with and without
0102. Use the same input bytes, preset, adapters and seed. Include one PNG, one
JPEG and a text-only control. Measure the interval from sending the request to
receiving its job ID separately from generation and compare the final pixels.
This interval includes network transfer. Worker timings alone miss request parsing.
Keep this comparison separate from the single-package option tests below.

## Read the timings

Keep the exact bytes of each HTTP request body, including warm-ups. Do not
reformat the JSON after sending it. Keep the **complete** successful response from
`GET /sdcpp/v1/jobs/{id}`, including the PNG. The optional performance object reports
microseconds and bytes. `image_job` is the sequence within this title process.
`process_elapsed_us` ends when the worker finishes the image, including saving and
encoding. HTTP transfer to a client is outside the measurement. `ready_to_job_us`
includes any delay in sending the job. `stages_us` tracks changes of the generation
stage. `steps_us` records up to 256 sampling intervals. Inner CPU timers and existing
Vulkan waits overlap other work. Do not sum them to estimate wall time. Memory fields
sample the same UMA pool, including the first and last steps. Free bytes and
largest free block are distinct. With measurements enabled, the server records
the SHA-256 of each request body and the previous successful request on this load.
Keep these fingerprints private along with the requests.

1. **cold** uses the first image in each fresh title process. Submit as soon as the
   model is ready. For a disk hit, prime the cache in a prior launch with exactly the
   same prompt and settings, then restart. Record first-ever and primed starts separately.
2. **warm** keeps the loaded model and changes the prompt after warm-up.
3. **edit** changes the instruction for the same single reference after warm-up.
   Use native ref_images. Keep the original file and the same ref_image_args during warm-up and measurement.

For each scenario collect five pairs with alternating AB and BA order, the same
nonnegative seed, explicit dimensions, one PNG and the same request within each
pair. Use one console, one package and one preset throughout. Keep the immediately
preceding request as previous_request for each warm or edit observation.
The base recording uses no LoRAs or hires pass.

To measure a packaged preset with LoRAs separately, add `"lora_count": 1` to the
recording below, adjusting the count for the number of enabled adapters. Use the
ordinary native API for this benchmark. Include the same ordered `lora` array
in every request and warm-up, for example
`"lora": [{"path": "styles/example.safetensors", "multiplier": 1}]`.
Use distinct relative paths, finite nonzero strengths and no extra adapter fields.
The report must confirm the count. Changing a path or strength across pairs
invalidates the series. The result gives only the count and sets
`primary_profile: false`. Evaluate this series separately from base timings.
Disk conditioning reuse is excluded. A reserved Desktop visit takes its adapters
from the selected preset and does not accept a client-supplied list or fixed seed.

This excerpt shows one pair. Add the other four pairs from distinct jobs, using
BA, AB, BA, AB in this example. Paths are relative to the recording file. Keep
recordings private.

~~~json
{
  "scenario": "warm",
  "preset": "FLUX.2 Klein 9B BF16",
  "encoder_type": "Q8_0",
  "option": "PS5SD_APR_SEGMENT",
  "pairs": [
    {
      "order": "AB",
      "A": {"job": "a1.json", "request": "p1.json", "previous_request": "warmup.json"},
      "B": {"job": "b1.json", "request": "p1.json", "previous_request": "warmup.json"}
    }
  ]
}
~~~

    python3 scripts/klein-perf.py compare recording.json

Comparison needs Pillow. The command checks the sealed component and preset
fingerprints, all reported switches, identical original request and warm-up bytes
within each pair, the model load order, actual inputs and exact
decoded RGB/RGBA pixels. Each PNG must have valid chunk checksums and a complete
end marker. The reported job duration must be positive. Startup time, time spent
waiting for the client and job time must add up to elapsed process time. Outer
stage durations, when present, must sum to job time. Sampling intervals must
fit within that time. Use JSON integers for dimensions and image counts. Neither
the warm-up nor the measured request can use an init image, mask, control image
or high-resolution pass. Both must match the declared LoRA configuration.
Each candidate job must have exercised the selected path.
A retry, fallback or unequal pixels invalidates the run. Acceptance requires at least
four wins, lower median time and median paired savings greater than the baseline
median absolute deviation. The same win and noise checks exclude client delay.
The output includes per-arm medians for phase durations, byte counters and memory
samples. Compare these to locate stalls. Keep each decision scoped to its scenario.
The primary profile requires reported Klein 9B, BF16 and Q8_0 in every job.
Each job must also report `klein_9b_components: true` for the selected three
components. This check also applies to manually created presets. A legacy
recording without that field can be examined separately and cannot confirm
the primary profile.
For 9B BF16 the default expected encoder is Q8_0, even when the preset label
does not mention it. For a separate alternate-encoder experiment, explicitly set
`encoder_type` to the reported type. Such a result has `primary_profile: false`.
Use only records with both `primary_profile` and `accepted` true for the main
target. The embedding row option always requires Q8_0.

## Inspect the disk layout separately

PS5SD_PERF=2 adds bounded range logging to `/data/PS5SD/weights.trace` and replaces
that file at the start of the next image. Retrieve it before then.

    python3 scripts/klein-perf.py trace weights.trace

S marks a graph segment. R is a demand range, H a segment hint and A another APR
submission. The body contains numeric file ids, offsets and lengths only. The reader
rejects a partial trace or dropped records. Compare repeated APR transfers with
distinct demand and the page-aligned segment footprint. In by_file, unused_apr_page_bytes
counts distinct pages submitted but never requested in any segment. It excludes
repeated transfers of those pages. Discontinuities include deliberate jumps over
unused ranges. Repeated passes can require the same pages again. Compare these
figures with the observed APR wait times before attributing a delay to disk layout.
A trace run is ineligible for timing. Consider a reversible
layout only if real traces show a meaningful avoidable gap.
