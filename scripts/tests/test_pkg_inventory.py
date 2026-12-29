# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic package trees only. No weights, server or title executable required."""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

path = Path(__file__).resolve().parents[1] / "pkg-inventory.py"
spec = importlib.util.spec_from_file_location("inventory", path)
pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pkg)


def components():
    net = [("img_in.weight", (4096, 128), "BF16"), ("txt_in.weight", (4096, 12288), "BF16")]
    net.extend((f"double_blocks.{i}.img_attn.qkv.weight", (12288, 4096), "BF16") for i in range(8))
    net.extend((f"single_blocks.{i}.linear1.weight", (36864, 4096), "BF16") for i in range(24))
    llm = [("token_embd.weight", (151936, 4096), "Q8_0")]
    for i in range(36):
        llm.extend([(f"blk.{i}.attn_q.weight", (4096, 4096), "Q8_0"),
                    (f"blk.{i}.attn_k.weight", (1024, 4096), "Q8_0"),
                    (f"blk.{i}.attn_q_norm.weight", (128,), "F32")])
    vae = [("encoder.conv_out.weight", (64, 512, 3, 3), "F32"),
           ("decoder.conv_in.weight", (512, 32, 3, 3), "F32")]
    return {"diffusion": net, "llm": llm, "vae": vae}


def header(tensors, gguf):
    """Describe virtual tensor payloads without allocating or hashing gigabytes."""
    def string(raw):
        return struct.pack("<Q", len(raw)) + raw

    total = 0
    data = bytearray()
    safe = {}
    if gguf:
        data.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 3))
        data.extend(string(b"general.alignment") + struct.pack("<II", 4, 64))
        data.extend(string(b"fixture.list") + struct.pack("<IIQ", 9, 8, 3))
        data.extend(string(b"one") + string(b"") + string(b"two"))
        data.extend(string(b"fixture.float") + struct.pack("<If", 6, 0.25))
    for name, shape, dtype in tensors:
        count = math.prod(shape)
        size = count // 32 * 34 if dtype == "Q8_0" else count * (4 if dtype == "F32" else 2)
        if gguf:
            data.extend(string(name.encode()) + struct.pack("<I", len(shape)))
            data.extend(struct.pack("<" + "Q" * len(shape), *reversed(shape)))
            data.extend(struct.pack("<IQ", {"F32": 0, "F16": 1, "BF16": 30, "Q8_0": 8}[dtype], total))
        else:
            safe[name] = dict(shape=shape, dtype=dtype, data_offsets=[total, total + size])
        total += size
    if gguf:
        data.extend(b"\0" * (-len(data) % 64))
        return bytes(data), total
    return string(json.dumps(safe).encode()), total


class Layout(unittest.TestCase):
    def test_formats_and_truncated_final_tensor(self):
        for role, tensors in components().items():
            for gguf in ([True] if role == "llm" else [True, False]):
                data, payload = header(tensors, gguf)
                total = len(data) + payload
                with self.subTest(role=role, gguf=gguf):
                    pkg.validate_layout(io.BytesIO(data), total, role)
                    with self.assertRaises(ValueError):
                        pkg.validate_layout(io.BytesIO(data), total - 1, role)

    def test_other_precisions_depth_and_latent_width(self):
        for role, original in components().items():
            invalid = [original[:-1]]
            if role == "vae":
                invalid.append(original[:-1] + [(original[-1][0], (512, 16, 3, 3), "F32")])
            else:
                invalid.append([(original[0][0], original[0][1], "F16")] + original[1:])
            for tensors in invalid:
                data, payload = header(tensors, role == "llm")
                with self.subTest(role=role), self.assertRaises(ValueError):
                    pkg.validate_layout(io.BytesIO(data), len(data) + payload, role)

    def test_klein_encoder_needs_padding_and_no_recurrent_blocks(self):
        llm = components()["llm"]
        for tensors in ([(llm[0][0], (151643, 4096), "Q8_0")] + llm[1:],
                        [(llm[0][0], (248320, 4096), "Q8_0")] + llm[1:],
                        llm + [("blk.0.ssm_conv1d.weight", (8192, 4), "F32")]):
            data, payload = header(tensors, True)
            with self.subTest(rows=tensors[0][1][0]), self.assertRaises(ValueError):
                pkg.validate_layout(io.BytesIO(data), len(data) + payload, "llm")

    def test_corrupt_array_and_offsets(self):
        broken = struct.pack("<4sIQQQ1sIIQ", b"GGUF", 3, 1, 1, 1, b"x", 9, 4, 1 << 62)
        with self.assertRaises(ValueError):
            pkg.validate_layout(io.BytesIO(broken), len(broken), "llm")
        data, payload = header(components()["vae"], False)
        doc = json.loads(data[8:])
        doc["decoder.conv_in.weight"]["data_offsets"][1] -= 1
        raw = json.dumps(doc).encode()
        with self.assertRaises(ValueError):
            pkg.validate_layout(io.BytesIO(struct.pack("<Q", len(raw)) + raw), len(raw) + 8 + payload, "vae")

    def test_overlapping_data_and_duplicate_names(self):
        vae = components()["vae"]
        data, payload = header(vae, False)
        doc = json.loads(data[8:])
        # JSON object order need not match physical weight order.
        def safe(obj):
            raw = json.dumps(obj).encode()
            return struct.pack("<Q", len(raw)) + raw

        reversed_data = safe(dict(reversed(doc.items())))
        pkg.validate_layout(io.BytesIO(reversed_data), len(reversed_data) + payload, "vae")
        second = doc[vae[1][0]]
        second["data_offsets"] = [pos - 4 for pos in second["data_offsets"]]
        overlap = safe(doc)
        raw = data[8:-1] + b", " + data[9:]
        duplicate = struct.pack("<Q", len(raw)) + raw

        text = components()["llm"]
        gguf, size = header(text, True)
        name, shape, _ = text[-1]
        offset = gguf.rindex(name.encode()) + len(name) + 4 + 8 * len(shape) + 4
        alias = gguf[:offset] + struct.pack("<Q", 0) + gguf[offset + 8:]
        repeated, extra = header(text + [text[-1]], True)
        for role, broken, length in (("vae", overlap, payload), ("vae", duplicate, payload),
                                     ("llm", alias, size), ("llm", repeated, extra)):
            with self.subTest(role=role, header=len(broken)), self.assertRaises(ValueError):
                pkg.validate_layout(io.BytesIO(broken), len(broken) + length, role)


class Inventory(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name).resolve()
        self.models = self.root / "models"
        self.file = self.root / pkg.NAME
        self.names = ("diffusion_models/9B model.safetensors", "text_encoders/8B.gguf", "vae/Клейн.safetensors")
        self.binding = dict(zip(pkg.ROLES, self.names))
        (self.root / "eboot.bin").write_bytes(b"fixture")
        (self.root / "loras").mkdir()
        (self.root / "loras/README.txt").write_bytes(b"ignored")
        sizes = {}
        for role, tensors in components().items():
            file = self.models / self.binding[role]
            file.parent.mkdir(parents=True)
            data, sizes[role] = header(tensors, role == "llm")
            file.write_bytes(data)
        # Only the header reader sees a virtual data region. The inventory
        # and all hashing operate on real files in this temporary directory.
        validate = pkg.validate_layout

        def virtual_file(stream, total, role):
            return validate(stream, total + sizes[role], role)

        virtual = mock.patch.object(pkg, "validate_layout", virtual_file)
        virtual.start()
        self.addCleanup(virtual.stop)

    def command(self, *args):
        with mock.patch.object(sys, "argv", [str(path), str(self.root), *args]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            pkg.main()

    def rejected(self, *args):
        with self.assertRaises(SystemExit) as failure:
            self.command(*args)
        self.assertEqual(failure.exception.code, 2)

    def preset(self, name="portrait", *, extra="", defaults="", model=None):
        target = self.root / (name + ".txt")
        paths = [model or self.names[0], self.names[1], "/app0/models/" + self.names[2]]
        target.write_text(f"# defaults: steps=4 {defaults}\n--diffusion-model\n{paths[0]}\n"
                          f"--llm={paths[1]}\n--vae\n{paths[2]}\n{extra}", encoding="utf-8")
        return str(target)

    def test_check_without_a_binary_or_hashing_full_weights(self):
        (self.root / "eboot.bin").unlink()
        (self.models / "tokenizers").mkdir()
        (self.models / "tokenizers/text.json").write_bytes(b"{}")
        (self.root / "loras/my style.safetensors").write_bytes(b"fixture")
        one = self.preset(defaults="loras=my%20style.safetensors:1,unused.safetensors:0")
        two = self.preset("moss", extra="--tokenizer\ntokenizers/text.json\n")
        with mock.patch.object(pkg, "record", side_effect=AssertionError("unexpected full hash")):
            self.command("--check-presets-only", "--preset", one, "--preset", two)
        self.assertFalse(self.file.exists())
        self.rejected("--check-presets-only")
        self.rejected("--check-presets-only", "--seal", "--preset", one)

    def test_presets_are_checked_before_writing_an_inventory(self):
        self.command("--seal", "--preset", self.preset())
        original = self.file.read_bytes()
        self.command("--preset", self.preset())
        for arg in ("--tokenizer\ntokenizers/missing.json", "--vae=", "--llm\n--vae",
                    "--clip_l\n/data/PS5SD/models/extra.gguf", "--lora-model-dir\n/data/PS5SD/loras"):
            with self.subTest(arg=arg):
                self.rejected("--seal", "--preset", self.preset(extra=arg))
                self.assertEqual(self.file.read_bytes(), original)
        self.assertNotIn(b"portrait", original)

    def test_preset_rejects_repeated_model_and_encoder_arguments(self):
        net, text, vae = self.names
        base = Path(self.preset())
        original = base.read_text(encoding="utf-8")
        base.write_text(original.replace("--llm=", "--qwen2vl="), encoding="utf-8")
        self.command("--check-presets-only", "--preset", str(base))
        self.command("--seal", "--preset", str(base))
        saved = self.file.read_bytes()
        for option in ("--qwen2vl=" + text, "--qwen2vl\n" + net, "--llm=" + text,
                       "--diffusion-model=" + net, "-m\n/app0/models/" + net, "--vae\n" + vae):
            with self.subTest(option=option):
                base.write_text(original + option + "\n", encoding="utf-8")
                self.rejected("--check-presets-only", "--preset", str(base))
                self.rejected("--seal", "--preset", str(base))
                self.assertEqual(self.file.read_bytes(), saved)

    def test_preset_paths_match_title_case_and_cannot_escape(self):
        for name in (self.names[0].upper(), "../eboot.bin", "a/../eboot.bin", "C:/outside", "a\\b", "README.txt",
                     "/app0/loras/README.txt", "a//b", "https://example.invalid/x", "empty.gguf"):
            with self.subTest(name=name):
                (self.models / "empty.gguf").touch()
                self.rejected("--check-presets-only", "--preset", self.preset(model=name))

    def test_missing_bad_or_duplicate_enabled_adapter(self):
        (self.root / "loras/good.safetensors").write_bytes(b"fixture")
        for rule in ("gone.safetensors:1", "good.safetensors:nan", "good.safetensors:1,good.safetensors:2",
                     "..%2fmodels%2ffile.safetensors:1", "%ff:1", "bad%2:1", "good.safetensors",
                     "good.safetensors:1e40", "good.safetensors:1e-40", "gone.safetensors:1e-400",
                     "good.safetensors:0.5 loras=good.safetensors:0.25"):
            with self.subTest(rule=rule):
                self.rejected("--check-presets-only", "--preset", self.preset(defaults="loras=" + rule))

    def test_index_requires_all_its_shards_inside_the_package(self):
        index = self.models / "split/model.safetensors.index.json"
        index.parent.mkdir()
        target = self.preset(model="split/" + index.name)
        args = ["--check-presets-only", "--preset", target]
        index.write_text(json.dumps({"weight_map": {"a": "one.safetensors", "b": "one.safetensors"}}))
        self.rejected(*args)
        (index.parent / "one.safetensors").write_bytes(b"fixture")
        self.command(*args)
        for bad in ("{}", '{"weight_map":{}}', '{"weight_map":{"a":"../' + self.names[0] + '"}}'):
            index.write_text(bad)
            self.rejected(*args)

    def test_renamed_weight_index_is_checked_but_tokenizer_json_is_not_an_index(self):
        index = self.models / "text.json"
        tokenizer = self.models / "tokenizer.safetensors.index.json"
        tokenizer.write_bytes(b'{"tokenizer":{}}')
        target = self.preset(model=index.name, extra="--tokenizer=" + tokenizer.name + "\n")
        args = ["--check-presets-only", "--preset", target]
        for name in (index.name, "missing.safetensors", "empty.safetensors", "../outside.safetensors",
                     "./" + self.names[0], "vae//x.safetensors"):
            (self.models / "empty.safetensors").write_bytes(b"")
            index.write_text(json.dumps({"weight_map": {"a": name}}))
            self.rejected(*args)
        index.write_text(json.dumps({"weight_map": {"a": self.names[0], "b": self.names[0]}}))
        self.command(*args)

    def test_preset_model_flags_match_the_title(self):
        source = (path.parents[1] / "ps5/app/models.cpp").read_text(encoding="utf-8")
        block = source.split("bool is_model_path_option(", 1)[1].split("};", 1)[0]
        self.assertEqual(set(pkg.MODEL_OPTIONS), set(re.findall(r'"(-[a-z0-9_-]+)"', block)))

    def test_explicit_binding_retained_and_explicitly_removed(self):
        self.command("--seal")
        original = self.file.read_bytes()
        doc = json.loads(original)
        self.assertEqual(set(doc), {"schema", "files"})
        self.assertEqual(len(doc["files"]), 4)
        self.assertEqual(doc["files"]["eboot.bin"]["sha256"], hashlib.sha256(b"fixture").hexdigest())
        self.command("--seal", "--klein-9b", *self.names)
        bound = self.file.read_bytes()
        self.assertEqual(json.loads(bound), {**doc, "klein_9b": self.binding})
        self.command()
        self.command("--seal")
        self.assertEqual(bound, self.file.read_bytes())
        self.rejected("--no-klein-preset")
        self.command("--seal", "--no-klein-preset")
        self.assertEqual(original, self.file.read_bytes())

    def test_checks_every_weight_and_executable_even_if_size_does_not_change(self):
        self.command("--seal", "--klein-9b", *self.names)
        original = self.file.read_bytes()
        for file in [self.root / "eboot.bin", *(self.models / name for name in self.names)]:
            with self.subTest(component=file.name):
                saved = file.read_bytes()
                file.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
                self.rejected()
                self.assertEqual(original, self.file.read_bytes())
                file.write_bytes(saved)
        (self.root / "loras/style.safetensors").write_bytes(b"x")
        self.rejected()
        self.command("--seal")
        self.assertIn("loras/style.safetensors", json.loads(self.file.read_bytes())["files"])

    def test_invalid_names_and_formats_rejected_before_hashing(self):
        net, text, vae = self.names
        with mock.patch.object(pkg, "record", side_effect=AssertionError("unexpected hashing")):
            for name in ("../eboot.bin", "/foo", "a\\b", "c:/foo", "bad\n--model",
                         "./" + net, "a//b", net + " ", "--vae", "absent", text, text.upper()):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    pkg.bound_components(self.root, dict(self.binding, diffusion=name))
            self.rejected("--seal", "--klein-9b", net, vae, text)
            for raw in (b"GGUF", struct.pack("<4sIQQ", b"GGUF", 3, 0, 0), b"wrong"):
                (self.models / text).write_bytes(raw)
                self.rejected("--seal", "--klein-9b", *self.names)
        self.assertFalse(self.file.exists())

    def test_missing_component_cannot_be_satisfied_by_external_copy(self):
        self.command("--seal", "--klein-9b", *self.names)
        previous = self.file.read_bytes()
        target = self.models / self.names[1]
        target.replace(self.root / "outside.gguf")
        self.rejected("--seal")
        self.assertEqual(previous, self.file.read_bytes())

    def test_linked_folder_is_rejected(self):
        target = self.root / "extra"
        target.mkdir()
        (target / "shadow").write_bytes(b"x")
        link = self.models / "alias"
        try:
            link.symlink_to(target, target_is_directory=True)
        except (NotImplementedError, OSError):
            if sys.platform != "win32":
                self.skipTest("directory symlinks unavailable")
            # Standard Windows accounts often lack symlink privileges.
            # An NTFS junction is another real directory reparse point.
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
            self.addCleanup(link.rmdir)
        self.rejected("--seal")
        self.assertFalse(self.file.exists())

    def test_distinct_path_and_handle_times_still_detect_real_changes(self):
        path = self.root / "eboot.bin"
        expected = pkg.identity(path.stat())

        def descriptor(ctime, inode=expected[1]):
            return SimpleNamespace(st_dev=expected[0], st_ino=inode, st_size=expected[2],
                                   st_mtime_ns=expected[3], st_ctime_ns=ctime)

        first = descriptor(expected[4] + 1)
        with mock.patch.object(pkg.os, "fstat", return_value=first):
            self.assertEqual(pkg.record(path, expected)["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        with mock.patch.object(pkg.os, "fstat", side_effect=[first, descriptor(expected[4] + 2)]):
            with self.assertRaisesRegex(ValueError, "changed while hashing"):
                pkg.record(path, expected)
        with mock.patch.object(pkg.os, "fstat", return_value=descriptor(expected[4], expected[1] + 1)):
            with self.assertRaisesRegex(ValueError, "changed before hashing"):
                pkg.record(path, expected)

    def test_changed_tree_during_later_file_is_not_sealed(self):
        self.command("--seal")
        previous = self.file.read_bytes()
        original = pkg.record

        def change(path, expected):
            item = original(path, expected)
            if path.name == "8B.gguf":
                (self.root / "eboot.bin").write_bytes(b"changed after hashing")
            return item

        with mock.patch.object(pkg, "record", change):
            self.rejected("--seal", "--klein-9b", *self.names)
        self.assertEqual(self.file.read_bytes(), previous)

    def test_interrupted_seal_keeps_prior_bytes_and_removes_temporary_file(self):
        self.command("--seal")
        saved = self.file.read_bytes()
        before = set(self.root.iterdir())
        for owner, name in ((pkg.os, "fsync"), (Path, "replace")):
            with self.subTest(step=name), mock.patch.object(owner, name, side_effect=OSError("interrupted")):
                self.rejected("--seal", "--klein-9b", *self.names)
                self.assertEqual(saved, self.file.read_bytes())
                self.assertEqual(before, set(self.root.iterdir()))

    def test_verify_missing_or_oversized_inventory_before_hashing(self):
        with mock.patch.object(pkg, "record", side_effect=AssertionError("unexpected hashing")):
            self.rejected()
            self.file.write_bytes(b" " * (pkg.LIMIT + 1))
            self.rejected()


if __name__ == "__main__":
    unittest.main()
