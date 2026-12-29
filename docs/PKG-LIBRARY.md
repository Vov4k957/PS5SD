# PS5SD V5 packaged library

Place main checkpoints or diffusion weights in models/ beside eboot.bin, encoders in models/text_encoders/, VAEs in models/vae/ and adapters in loras/. The README files in the release can be removed. LoRA subfolders are supported.

The Installed list merges top-level standalone files and presets. The component picker scans both model trees recursively. Create a preset for a separate diffusion network and check compatibility of its components. Custom names are allowed. A preset names each component by its actual relative path, so edit that path after a rename. Known catalog sets with matching paths and sizes can supply a missing catalog preset on startup.

The Installed list marks a complete preset with **PKG**. **Partial PKG**
means the main file is in the title but another declared file or enabled
adapter could not be confirmed there. This includes missing or empty
files. The components view labels individual files. A label does not
guarantee that the architecture is compatible or will fit in memory.

For identical relative names the bundled copy wins. Use a distinct name
for a new download. With console storage selected, downloads and uploads
stay in /data/PS5SD/models and /data/PS5SD/loras. Presets and metadata are
writable outside the title. Explicit storage settings and absolute preset
paths are preserved.

The server resolves packaged and external adapters by relative path. The APR reader accepts packaged adapters via the same eligible tensor loading path as model files. Inspect APRLOAD in app.log to confirm use for a particular adapter.

## Check a library before packaging

Keep the network, every encoder, any external tokenizer, VAE and enabled
LoRAs in the same title. A matching VAE can be shared by multiple presets.
For example, Klein 9B uses a Qwen3 8B text encoder. MOSS-Image uses
Qwen3.5 9B and its own tokenizer. They can share one FLUX.2 VAE.
Keep different encoder files under distinct paths. Store a separate
tokenizer under `models/tokenizers/` and reference it with `--tokenizer`.
Keep adapter paths relative to `loras/`.

When you select a preset, its model paths take precedence over old
entries in `server-args.txt`, including `--llm=...` and `--tokenizer=...`.
Before switching away from a working model, PS5SD checks a manual
Klein 9B preset for repeated model, encoder or VAE options and known
incompatible headers. A Qwen3.5 encoder from MOSS-Image is incompatible
even if the embedding width matches. The title repeats the check at startup.

For a recognized standalone Klein 9B network, include a Qwen3 8B encoder
and a FLUX.2 VAE. Without a separate full checkpoint, missing components
stop the switch. An explicitly requested alternate decoder in manual mode
can supply decoding unless it is restricted to previews. The loader still
handles unknown layouts and sharded weights in manual mode. Reserved chat
visits require the complete components described below.

To check an unpacked directory before building a title, pass each
writable preset explicitly. Presets may use relative model names or
absolute `/app0/models/` paths. The latter pin the packaged files.
Both a model option followed by its value on the next line and
`--llm=/app0/models/text_encoders/encoder.gguf` are supported. The title
also accepts `--params-backend=diffusion=disk` as a single line.

Use only one spelling for the encoder. The loader assigns both `--llm`
and its older alias `--qwen2vl` to the same field. A second assignment
can change which encoder loads. The inventory check rejects repeats of
either spelling, duplicate model or VAE options, and the same weight
named as both `--model` and `--diffusion-model`. It checks the paths
declared in the preset. The title checks component roles at runtime.

~~~sh
python3 scripts/pkg-inventory.py path/to/PPSA99576 --check-presets-only --preset path/to/klein.txt --preset path/to/moss.txt
~~~

This check compares exact paths, sizes and enabled adapters against the
package tree. A weight path ending in `.json` names a safetensors index,
including a renamed index. The `--tokenizer` JSON file contains tokenizer
data and needs no weight map. Shared files count once. The check works
without a title binary, skips payload hashes and leaves the inventory
untouched. Chat compatibility requires a separate check.

The same repeatable `--preset` option works when sealing or verifying the
final tree. A missing component stops the seal before it can replace the
inventory. It stores file identities. Pass the presets again after
editing their settings or paths. For the standard Klein layout,
use the explicit binding below to check its architecture as well.

## Bundled FLUX.2 Klein 9B BF16

For the **distilled** 9B model, place all three components inside the same
title. Example names below can be replaced with actual paths relative to
the title's models directory. Use forward slashes even on Windows. The
binding is explicit because Base and distilled weights can share a layout.

~~~text
PPSA99576/
  eboot.bin
  models/
    diffusion_models/flux-2-klein-9b.safetensors
    text_encoders/Qwen3-8B-Q8_0.gguf
    vae/flux2-vae.safetensors
  loras/
~~~

From the repository root, seal the final title folder on the PC. Replace
the title path in both commands. The first command is one line.

~~~sh
python3 scripts/pkg-inventory.py --seal path/to/PPSA99576 --klein-9b diffusion_models/flux-2-klein-9b.safetensors text_encoders/Qwen3-8B-Q8_0.gguf vae/flux2-vae.safetensors
python3 scripts/pkg-inventory.py path/to/PPSA99576
~~~

Before hashing, the script checks paths, tensor layouts, stored types and
the declared data extents for the selected components. A wrong architecture
or truncated file can be caught here before repacking. It checks the file
list and identities again after hashing, then replaces ps5sd-inventory.json
with the sealed inventory and binding. Keep that file in the title.
Sealing again keeps the binding, including when a component has been replaced. Use the three paths again after renaming files. The
option --no-klein-preset together with --seal drops the binding.

On normal startup the title checks inventory membership and sizes for the
executable and each file. It recognizes the 8 double and 24 single blocks of
the BF16 network, the 36-layer Qwen3-8B Q8_0 encoder and the 32-channel
FLUX.2 autoencoder by representative tensor shapes and types. These checks
cannot prove that training or distillation matches the operator's choice.
The loader still validates actual model data. Use a single file per component.

A matching set creates the preset **FLUX.2 Klein 9B BF16 (PKG)** with ID
flux2-klein-9b-bf16-pkg. Select it in Models. Defaults are 512×512, Euler,
4 steps, CFG 1 and diffusion weights on disk. The active selection and
existing presets stay intact. The generated preset pins /app0 paths so a
missing packaged file cannot silently select a download with the same name.
Removing the binding leaves an existing writable preset in place. If the
package changes paths, update that preset or remove it before the next
normal startup to let the title recreate it. No weights are downloaded.

## Strict Klein runs

PS5SD_PKG_ONLY=1 requires the model arguments to name regular files in /app0/models/.
A requested LoRA must resolve to /app0/loras/. In this mode sd-server reads
optional embeddings and hires upscalers from models/embeddings and models/upscalers
inside the title. External directory overrides are refused. The loader also checks
components reached through a safetensors index. Keep the selected Klein network,
text encoder, VAE and any separate model components together in one title. The fit
route reports all_packaged only when all recorded sources are present and bundled.

An index may be up to 2 MiB. Use a nonempty `weight_map` whose entries
name files relative to the index directory. A missing, empty or invalid
shard prevents the preset from being listed as complete. Library and fit
totals include the index and count each shard once per index. The loader
still checks the actual tensors. The automatic Klein profile requires
one file per component.
For the sealed inventory and comparisons see [Klein measurements](KLEIN-PERF.md).

## Reserved chat visits

The [chat API](API.md#optional-klein-measurements-and-chat) uses a
per-visit revision to keep the selected preset and adapter strengths
consistent from standby through the final image request on titles that
advertise this capability. The revision covers the selection and settings.
The PC inventory separately records the weight file digests.

For custom Klein 9B presets the title checks the same block structure
at other precisions. It checks all 8 double and 24 single blocks, both
inputs (128 and 12288), the 36 Qwen3 layers including query normalization,
the 4096-wide embedding with its padding token, and both sides of the
32-channel VAE. CLIP, T5, Qwen3.5 and a Wan VAE cannot stand in for these
components. The header check rejects a recognized primary component in
the LoRA slot and a recognized LoRA in a primary slot. It does not read
the complete payload. A `tight` fit still needs a test on the device.
