#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Seal or verify the final title tree before packaging. Never modifies weights."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from urllib.parse import unquote

NAME = "ps5sd-inventory.json"


ROLES = ("diffusion", "llm", "vae")
LIMIT = 2 << 20

# Kept in sync with is_model_path_option() by test_pkg_inventory.py.
MODEL_OPTIONS = frozenset("""
    -m --model --diffusion-model --high-noise-diffusion-model --vae --taesd --tae
    --clip_l --clip_g --clip_vision --t5xxl --llm --llm_vision --control-net
    --upscale-model --photo-maker --audio-vae --tokenizer --qwen2vl --qwen2vl_vision
    --uncond-diffusion-model --audio-encoder --embeddings-connectors --ip-adapter
    --motion-module --pulid-weights --ad-model
""".split())
DIRECTORIES = {"--lora-model-dir": "loras", "--hires-upscalers-dir": "models", "--embd-dir": "models"}


def linked(path):
    # rglob can descend into a Windows junction before the file pass.
    # Reject reparse points as well as symlinks before descending.
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def library_files(base):
    if not base.is_dir() or linked(base):
        raise ValueError(f"missing or linked folder {base.name}")
    for path in sorted(base.iterdir()):
        if linked(path):
            raise ValueError(f"linked library component {path}")
        if path.is_dir():
            yield from library_files(path)
        elif not path.is_file():
            raise ValueError(f"invalid library component {path}")
        elif path.name != "README.txt":
            yield path


def check_ranges(ranges):
    # Descriptors can come in any order. Padding and empty tensors are legal.
    ranges.sort()
    previous = 0
    for start, end in ranges:
        if start == end:
            continue
        if start < previous:
            raise ValueError("overlapping tensor data")
        previous = end


def gguf_tensors(stream, total):
    """Read only GGUF descriptors. Skip metadata payloads, including string arrays."""
    def take(n):
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF header")
        return data

    def uint(n=8):
        return int.from_bytes(take(n), "little")

    def skip(n):
        if n > total - stream.tell():
            raise ValueError("GGUF metadata outside file")
        stream.seek(n, os.SEEK_CUR)

    def name():
        n = uint()
        if n > 1 << 20:
            raise ValueError("invalid GGUF name")
        return take(n).decode("utf-8")

    if take(4) != b"GGUF" or uint(4) not in (2, 3):
        raise ValueError("expected GGUF v2 or v3")
    count, meta = uint(), uint()
    if not 0 < count <= 200000 or meta > 100000:
        raise ValueError("invalid GGUF descriptor count")
    width = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
    alignment = 32
    for _ in range(meta):
        key, kind = name(), uint(4)
        if key == "general.alignment" and kind == 4:
            alignment = uint(4)
            if not alignment or alignment & (alignment - 1):
                raise ValueError("invalid GGUF alignment")
            continue
        n = 1
        if kind == 9:
            kind, n = uint(4), uint()
        if kind == 8:
            if n > (total - stream.tell()) // 8:
                raise ValueError("invalid GGUF string count")
            for _ in range(n):
                skip(uint())
        elif kind < len(width) and width[kind]:
            skip(n * width[kind])
        else:
            raise ValueError("unsupported GGUF metadata")

    types = {0: "F32", 1: "F16", 8: "Q8_0", 30: "BF16"}
    last = 0
    names, ranges = set(), []
    for _ in range(count):
        key, rank = name(), uint(4)
        if key in names:
            raise ValueError("duplicate GGUF tensor name")
        names.add(key)
        if rank > 8:
            raise ValueError("invalid GGUF rank")
        shape = tuple(uint() for _ in range(rank))[::-1]
        kind, offset = uint(4), uint()
        dtype = types.get(kind, f"ggml_{kind}")
        end = offset + tensor_size(shape, dtype)
        ranges.append((offset, end))
        last = max(last, end)
        yield key, shape, dtype
    start = (stream.tell() + alignment - 1) & -alignment
    if start + last > total:
        raise ValueError("truncated GGUF tensor data")
    check_ranges(ranges)


def tensor_size(shape, dtype):
    if any(type(x) is not int or x < 0 or x > 0x7fffffff for x in shape):
        raise ValueError("invalid tensor shape")
    if dtype == "Q8_0":
        if not shape or shape[-1] % 32:
            raise ValueError("invalid Q8_0 row length")
        return math.prod(shape) // 32 * 34
    width = {"F32": 4, "F16": 2, "BF16": 2}.get(dtype)
    # Unrelated, unrecognized auxiliary encodings are left to the loader.
    return math.prod(shape) * width if width else 0


def safe_tensors(stream, total):
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate safetensors key")
        return obj

    n = int.from_bytes(stream.read(8), "little")
    if not 2 <= n <= min(100 << 20, total - 8):
        raise ValueError("invalid safetensors header length")
    header = json.loads(stream.read(n), object_pairs_hook=unique_keys)
    if not isinstance(header, dict):
        raise ValueError("expected a safetensors header")
    ranges = []
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, dict) or not isinstance(info.get("shape"), list) or not isinstance(info.get("dtype"), str):
            raise ValueError("invalid safetensors descriptor")
        shape, dtype, offsets = tuple(info["shape"]), info["dtype"], info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            raise ValueError("missing safetensors offsets")
        start, end = offsets
        expected = tensor_size(shape, dtype)
        if not 0 <= start <= end <= total - 8 - n or (expected and end - start != expected):
            raise ValueError("invalid or truncated safetensors data")
        ranges.append((start, end))
        yield key, shape, dtype
    check_ranges(ranges)


def validate_layout(stream, total, role):
    """Match the same component signatures as ps5/app/net_family.cpp before hashing."""
    gguf = stream.read(4) == b"GGUF"
    stream.seek(0)
    if role == "llm" and not gguf:
        raise ValueError("the Q8_0 encoder must be in GGUF")
    tensors = gguf_tensors(stream, total) if gguf else safe_tensors(stream, total)
    counts, found = {}, set()
    for name, shape, dtype in tensors:
        if len(shape) >= 2:
            counts[dtype] = counts.get(dtype, 0) + math.prod(shape)
        key = re.sub(r"^(?:(?:model\.diffusion_model|diffusion_model|transformer|base_model\.model|unet)\.)+", "", name)
        key = key.lower().replace("_", ".")
        if not key.endswith(".weight"):
            continue
        key = key[:-7]
        if ".lora." in key:
            raise ValueError("expected separate base weights")
        if key in ("img.in", "x.embedder") and shape == (4096, 128) and dtype == "BF16":
            found.add("image")
        if key in ("txt.in", "context.embedder") and shape == (4096, 12288) and dtype == "BF16":
            found.add("context")
        if key.endswith((".ssm.conv1d", ".linear.attn.conv1d")):
            raise ValueError("the Klein encoder cannot use recurrent layers")
        if key in ("token.embd", "model.embed.tokens") and len(shape) == 2 and \
                shape[0] > 151643 and shape[0] != 248320 and shape[1] == 4096 and dtype == "Q8_0":
            found.add("table")
        if len(shape) == 4 and shape[2:] == (3, 3) and dtype in ("F16", "F32", "BF16"):
            if key.endswith("encoder.conv.out") and shape[0] == 64 and shape[1] > 0:
                found.add("encoder")
            if key.endswith("decoder.conv.in") and shape[0] > 0 and shape[1] == 32:
                found.add("decoder")
        m = re.fullmatch(r"(double\.blocks|transformer\.blocks|single\.(?:transformer\.)?blocks|blk|model\.layers)"
                         r"\.(\d+)\.(.+)", key)
        if not m:
            continue
        block, layer, suffix = m[1], int(m[2]), m[3]
        if block in ("blk", "model.layers"):
            if layer >= 36:
                raise ValueError("unexpected encoder depth")
            if suffix in ("attn.q", "self.attn.q.proj") and shape == (4096, 4096) and dtype == "Q8_0":
                found.add(("q", layer))
            if suffix in ("attn.k", "self.attn.k.proj") and shape == (1024, 4096) and dtype == "Q8_0":
                found.add(("k", layer))
            if suffix in ("attn.q.norm", "self.attn.q.norm") and shape == (128,):
                found.add(("norm", layer))
        elif block.startswith("single."):
            if layer >= 24:
                raise ValueError("unexpected single-block depth")
            if suffix in ("linear1", "attn.to.qkv.mlp.proj") and shape == (36864, 4096) and dtype == "BF16":
                found.add(("single", layer))
        else:
            if layer >= 8:
                raise ValueError("unexpected double-block depth")
            if dtype == "BF16" and ((suffix == "img.attn.qkv" and shape == (12288, 4096)) or
                                    (suffix == "attn.to.q" and shape == (4096, 4096))):
                found.add(("double", layer))
    precision = max(sorted(counts), key=counts.get, default=None)
    if role == "diffusion":
        required = {"image", "context"} | {("double", i) for i in range(8)} | {("single", i) for i in range(24)}
        if not required <= found or found & {"table", "decoder"} or precision != "BF16":
            raise ValueError("expected FLUX.2 Klein 9B BF16 diffusion weights")
    elif role == "llm":
        required = {"table"} | {(kind, i) for kind in ("q", "k", "norm") for i in range(36)}
        if not required <= found or found & {"image", "decoder"} or precision != "Q8_0":
            raise ValueError("expected Qwen3 8B Q8_0 text encoder")
    elif not {"encoder", "decoder"} <= found or found & {"image", "table"}:
        raise ValueError("expected a 32-channel FLUX.2 VAE")


def plain_name(name):
    return (isinstance(name, str) and name and name.strip() == name and name[0] not in "-#"
            and not any(c in name for c in "\\:") and not any(ord(c) < 32 or ord(c) == 127 for c in name)
            and all(part not in ("", ".", "..") and not part.endswith((" ", ".")) for part in name.split("/")))


def enabled_loras(value):
    """Match the web UI's encoded name:strength pairs. A zero strength is off."""
    if len(value) > 2000 or not re.fullmatch(r"[a-zA-Z0-9._+:\-,/%]+", value):
        raise ValueError("invalid LoRA defaults")
    seen = set()
    for pair in value.split(","):
        raw, _, scale = pair.rpartition(":")
        if not raw or not re.fullmatch(r"[0-9.+eE-]+", scale):
            raise ValueError("invalid LoRA multiplier")
        amount = float(scale)
        # Match the title's strtof range checks. Do not silently disable
        # an adapter when a nonzero decimal underflows to zero.
        if not amount and not re.search(r"[1-9]", scale.lower().partition("e")[0]):
            continue
        if not 1.17549435e-38 <= abs(amount) <= 3.4028235e38:
            raise ValueError("LoRA multiplier outside float32 range")
        if re.search(r"%(?![0-9a-fA-F]{2})", raw):
            raise ValueError("invalid percent encoding in LoRA path")
        name = unquote(raw, errors="strict")
        if (not plain_name(name) or name in seen or
                not name.lower().endswith((".gguf", ".safetensors", ".ckpt", ".sft"))):
            raise ValueError(f"invalid or repeated LoRA {name}")
        seen.add(name)
        yield "loras/" + name


def preset_paths(text, *, indexes=None):
    """Only inspect the paths a preset declares. Never run preset arguments."""
    args, adapters = [], []
    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            if key.strip().lower() == "defaults":
                adapters = [w[6:] for w in value.split() if w.startswith("loras=")]
        elif line:
            args.append(line)
    assigned = {}
    lines = iter(args)
    for line in lines:
        flag, eq, value = line.partition("=")
        if flag not in MODEL_OPTIONS and flag not in DIRECTORIES:
            continue
        if not eq:
            value = next(lines, "")
        if flag in DIRECTORIES:
            base = "/app0/" + DIRECTORIES[flag]
            if value != base and not (value.startswith(base + "/") and plain_name(value[len(base) + 1:])):
                raise ValueError(f"{flag} must stay under {base}")
            continue
        name = value.removeprefix("/app0/models/")
        if not plain_name(name):
            raise ValueError(f"missing or external path for {flag}")
        # sd-server takes the last value for each of these destinations.
        # An alias may be used on its own, never to shadow another value.
        role = {"-m": "--model", "--qwen2vl": "--llm"}.get(flag, flag)
        if role in ("--model", "--diffusion-model", "--llm", "--vae"):
            if role in assigned:
                raise ValueError(f"repeated model option {role}")
            assigned[role] = name
        path = "models/" + name
        # The loader accepts any .json weight index, regardless of its
        # basename. A tokenizer is JSON data and never a weight map.
        if indexes is not None and flag != "--tokenizer" and name.endswith(".json"):
            indexes.add(path)
        yield path
    if "--model" not in assigned and "--diffusion-model" not in assigned:
        raise ValueError("preset has no main model")
    if assigned.get("--model") == assigned.get("--diffusion-model"):
        raise ValueError("the same network is named twice")
    if len(adapters) > 1:
        raise ValueError("repeated LoRA list")
    if adapters:
        yield from enabled_loras(adapters[0])


def check_presets(root, presets, files):
    # Match the exact on-disc case even on a case-insensitive staging PC.
    available = {p.relative_to(root).as_posix(): p for p in files}
    needed = set()
    for preset in presets:
        if linked(preset) or not preset.is_file() or preset.stat().st_size > LIMIT:
            raise ValueError(f"invalid preset {preset.name}")
        indexes = set()
        paths = set(preset_paths(preset.read_text(encoding="utf-8"), indexes=indexes))
        for key in sorted(indexes):
            if key in available:
                index = available[key]
                if index.stat().st_size > LIMIT:
                    raise ValueError(f"oversized shard index {key}")
                doc = json.loads(index.read_bytes())
                mapping = doc.get("weight_map") if isinstance(doc, dict) else None
                if not isinstance(mapping, dict) or not mapping or not all(plain_name(s) for s in mapping.values()):
                    raise ValueError(f"invalid shard index {key}")
                shards = {key.rpartition("/")[0] + "/" + s for s in mapping.values()}
                if key in shards:
                    raise ValueError(f"self-referencing shard index {key}")
                paths.update(shards)
        missing = sorted(key for key in paths if key not in available or not available[key].stat().st_size)
        if missing:
            raise ValueError(f"{preset.name} needs " + ", ".join(missing))
        needed.update(paths)
    return needed


def bound_components(root, names):
    """Use model-relative POSIX names in the title, even when sealing on Windows."""
    if not isinstance(names, dict) or set(names) != set(ROLES):
        raise ValueError("the Klein binding requires diffusion, llm and vae")
    result = {}
    paths = set()
    for role in ROLES:
        name = names[role]
        if not plain_name(name):
            raise ValueError(f"{role} must be a plain relative path below models/ using /")
        file = root / "models" / name
        if name.casefold() in paths:
            raise ValueError("use three distinct components for Klein")
        paths.add(name.casefold())
        component = root
        for part in ("models", *name.split("/")):
            component = component / part
            if not component.exists() or linked(component):
                raise ValueError(f"missing or linked Klein component: {name}")
        if not file.is_file() or file.resolve() != file.absolute():
            raise ValueError(f"invalid Klein component: {name}")
        try:
            with file.open("rb") as stream:
                validate_layout(stream, os.fstat(stream.fileno()).st_size, role)
        except (ValueError, OverflowError, RecursionError) as error:
            raise ValueError(f"{role} ({name}): {error}") from error
        result[role] = name
    return result


def existing_binding(file):
    if not file.exists():
        return None
    if not file.is_file() or file.stat().st_size > LIMIT:
        raise ValueError("invalid inventory file")
    doc = json.loads(file.read_bytes())
    if (not isinstance(doc, dict) or type(doc.get("schema")) is not int or doc["schema"] != 1 or
            not isinstance(doc.get("files"), dict) or
            ("klein_9b" in doc and not isinstance(doc["klein_9b"], dict))):
        raise ValueError("invalid inventory")
    return doc.get("klein_9b")


def identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def record(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        # On Windows stat(path) and fstat(handle) can give different
        # meanings to ctime. Match device/inode, length and mtime across
        # the two APIs. Keep full timestamp checks within each API.
        opened = identity(os.fstat(stream.fileno()))
        if opened[:4] != expected[:4] or identity(path.stat()) != expected:
            raise ValueError(f"{path} changed before hashing")
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
        if identity(os.fstat(stream.fileno())) != opened:
            raise ValueError(f"{path} changed while hashing")
    return {"bytes": expected[2], "sha256": digest.hexdigest()}


def snapshot(root):
    files = [root / "eboot.bin"]
    if not files[0].is_file() or linked(files[0]):
        raise ValueError("missing or linked eboot.bin")
    for folder in ("models", "loras"):
        files.extend(library_files(root / folder))
    if not any(path.is_relative_to(root / "models") for path in files):
        raise ValueError("the title has no model files")
    seen = {p: identity(p.stat()) for p in files}
    if any(not info[2] for info in seen.values()):
        raise ValueError("empty package component")
    return seen


def inventory(root, klein=None, presets=()):
    files = snapshot(root)
    if presets:
        check_presets(root, presets, files)
    if klein is not None:
        klein = bound_components(root, klein)
    data = {p.relative_to(root).as_posix(): record(p, expected) for p, expected in files.items()}
    # A large encoder can take minutes to hash. Check that the already
    # sealed executable, earlier weights and directory membership stayed put.
    if snapshot(root) != files:
        raise ValueError("package contents changed while hashing")
    doc = {"schema": 1, "files": data}
    if klein is not None:
        if not all("models/" + value in data for value in klein.values()):
            raise ValueError("Klein component missing from inventory")
        doc["klein_9b"] = klein
    return doc


def write_inventory(file, encoded):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as out:
            temp = Path(out.name)
            out.write(encoded)
            out.flush()
            os.fsync(out.fileno())
        temp.replace(file)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("title", type=Path)
    parser.add_argument("--seal", action="store_true", help="write the inventory (default verifies it)")
    parser.add_argument("--preset", action="append", default=[], type=Path, metavar="FILE",
                        help="also check a preset and its enabled LoRAs (repeat for more presets)")
    parser.add_argument("--check-presets-only", action="store_true",
                        help="check declared files without a title binary, hashing or writing an inventory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--klein-9b", nargs=3, metavar=("BF16", "Q8_0", "VAE"),
                       help="bind a distilled FLUX.2 Klein 9B preset to three paths relative to models/")
    group.add_argument("--no-klein-preset", action="store_true", help="explicitly drop a previous binding when sealing")
    args = parser.parse_args()
    if args.no_klein_preset and not args.seal:
        parser.error("--no-klein-preset requires --seal")
    if args.check_presets_only and (not args.preset or args.seal or args.klein_9b):
        parser.error("--check-presets-only needs --preset and cannot seal or bind a title")
    try:
        root = args.title.resolve(strict=True)
        if args.check_presets_only:
            files = list(library_files(root / "models"))
            if (root / "loras").exists():
                files.extend(library_files(root / "loras"))
            used = check_presets(root, args.preset, files)
            plural = "" if len(args.preset) == 1 else "s"
            print(f"{len(args.preset)} preset{plural}, {len(used)} distinct files, "
                  f"{sum((root / key).stat().st_size for key in used)} bytes")
            return
        file = root / NAME
        if file.is_symlink() or (file.exists() and (linked(file) or not file.is_file())):
            raise ValueError("linked or invalid inventory")
        if not args.seal and (not file.exists() or file.stat().st_size > LIMIT):
            raise ValueError("inventory missing or too large, do not package this tree")
        if args.klein_9b:
            klein = dict(zip(ROLES, args.klein_9b))
        else:
            klein = None if args.no_klein_preset else existing_binding(file)
        doc = inventory(root, klein, args.preset)
        encoded = (json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        if len(encoded) > LIMIT:
            raise ValueError("inventory exceeds two MiB")
        if args.seal:
            write_inventory(file, encoded)
        if file.stat().st_size != len(encoded) or file.read_bytes() != encoded:
            raise ValueError("inventory missing or stale, do not package this tree")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{len(doc['files'])} components, inventory SHA-256 {hashlib.sha256(encoded).hexdigest()}")


if __name__ == "__main__":
    main()
