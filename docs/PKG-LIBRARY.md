# PS5SD V5 packaged library

Place main checkpoints or diffusion weights in models/ beside eboot.bin, encoders in models/text_encoders/, VAEs in models/vae/ and adapters in loras/. The README files in the release can be removed. LoRA subfolders are supported.

The Installed list merges top-level standalone files and presets. The component picker scans both model trees recursively. Create a preset for a separate diffusion network and check compatibility of its components. Custom names are allowed. A preset names each component by its actual relative path, so edit that path after a rename. Known catalog sets with matching paths and sizes can supply a missing catalog preset on startup.

The web UI marks bundled weights with PKG. For identical relative names the bundled copy wins. Use a distinct name for a new download. With console storage selected, downloads and uploads stay in /data/PS5SD/models and /data/PS5SD/loras. Presets and metadata are writable outside the title. Explicit storage settings and absolute preset paths are preserved.

The server resolves packaged and external adapters by relative path. The APR reader accepts packaged adapters via the same eligible tensor loading path as model files. Inspect APRLOAD in app.log to confirm use for a particular adapter.
