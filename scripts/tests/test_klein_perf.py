# SPDX-License-Identifier: GPL-3.0-or-later
"""Small, synthetic recordings. No model or console required."""
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, PngImagePlugin

spec = importlib.util.spec_from_file_location("klein_perf", Path(__file__).parents[1] / "klein-perf.py")
perf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(perf)


def frame(tag, color=(7, 8, 9)):
    output = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add_text("run", tag)
    Image.new("RGB", (4, 3), color).save(output, "PNG", pnginfo=info)
    return dict(index=0, b64_json=base64.b64encode(output.getvalue()).decode())


class Recording(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def save(self, name, data):
        raw = json.dumps(data, sort_keys=True).encode()
        (self.root / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest().upper()

    def recording(self, scenario="edit", change=None, same=False, option=None, warmup=None, fields=None,
                  lora_count=0):
        option = option or ("PS5SD_PHOTO_CACHE" if scenario == "edit" else "PS5SD_LOAD_WAKE")
        request = dict(prompt="new instruction", width=4, height=3, seed=5)
        if scenario == "edit":
            request["ref_images"] = [frame("photo")["b64_json"]]
        request.update(fields or {})
        body = self.save("request", request)
        previous = dict(request, prompt=request["prompt"] if same else "previous")
        previous.update(warmup or {})
        prior = self.save("previous", previous)
        pairs = []
        cold = scenario == "cold"
        for i in range(5):
            pair = dict(order="BA" if i % 2 else "AB")
            for arm in "AB":
                job = arm + str(i)
                pair[arm] = dict(job=job, request="request", previous_request="previous")
                elapsed = 90 if arm == "B" else 100
                p = dict(schema=1, level=1, image_job=1 if cold else 2, load_index=1,
                         request_sha256=body, previous_request_sha256="" if cold else prior,
                         family="FLUX.2 Klein 9B", package_sha256="A"*64, preset_sha256="B"*64,
                         stored_type="BF16", encoder_type="Q8_0", klein_9b_components=True, steps_truncated=False,
                         options={"PS5SD_PKG_ONLY": 1, option: int(arm == "B")},
                         input=dict(width=4, height=3, steps=4, seed=5, batch=1, loras=lora_count,
                                    references=int(scenario == "edit"), init_image=False,
                                    hires=False, sampler=0, scheduler=0),
                         counters=dict(attempts=1, apr_wait_errors=0, apr_fallbacks=0,
                                       **{perf.EVIDENCE[option]: int(arm == "B")}),
                         job_us=elapsed, model_load_us=9, discovery_us=1, ready_to_job_us=15,
                         process_to_ready_us=20, process_elapsed_us=elapsed + 35)
                if option == "PS5SD_GGUF_BUFFERED":
                    p["counters"]["gguf_buffered_skips"] = 0
                    p["load_counters"] = dict(gguf_scans=1, gguf_skipped_bytes=9)
                    p["load_counters"]["gguf_seeks" if arm == "A" else "gguf_buffered_skips"] = 3
                if option == "PS5SD_APR_REUSE_ID":
                    p["options"]["PS5SD_APR_SEGMENT"] = 1
                    p["counters"].update(apr_resolves=3 - int(arm == "B"), apr_reuses=2,
                                         apr_page_checks=2, apr_delivered_bytes=8192)
                    p["load_counters"] = {"apr_resolves": 2}
                if option == "PS5SD_APR_CACHE_MIB":
                    p["options"][option] = 8 if arm == "B" else 0
                    p["counters"].update(apr_bytes=(1 if arm == "B" else 2) * 16384,
                                         apr_page_checks=2, apr_delivered_bytes=8192)
                if option == "PS5SD_KLEIN_ROWS":
                    p["options"]["PS5SD_STREAM_EMBED"] = 1
                    p["counters"].update(te_unique_rows=3, te_read_ranges=3 - int(arm == "B"),
                                         te_row_hits=0, te_read_bytes=3 * 4352)
                item = dict(kind="img_gen", id=job, status="completed", cancel_requested=False,
                            performance=p, result=dict(images=[frame(job)], output_format="png"))
                if change and arm == "B":
                    change(item, p, i)
                self.save(job, item)
            pairs.append(pair)
        spec = dict(scenario=scenario, option=option, pairs=pairs, preset="FLUX.2 Klein 9B BF16")
        if lora_count:
            spec["lora_count"] = lora_count
        if option == "PS5SD_APR_CACHE_MIB":
            spec["cache_mib"] = 8
        self.save("recording", spec)
        return self.root / "recording"

    def test_metadata_can_differ(self):
        for scenario in ("cold", "warm", "edit"):
            with self.subTest(scenario=scenario):
                self.assertTrue(perf.compare(self.recording(scenario))["accepted"])

    def test_row_evidence_distinguishes_hits_from_batching(self):
        flag = "PS5SD_KLEIN_ROWS"
        cold = perf.compare(self.recording("cold", option=flag))
        self.assertTrue(cold["accepted"])
        self.assertEqual(cold["medians"]["B"]["counters.te_row_hits"], 0)

        def hits(job, report, index):
            report["counters"].update(te_row_hits=1, te_read_bytes=2 * 4352)
        self.assertTrue(perf.compare(self.recording("warm", hits, option=flag))["accepted"])
        for bad in (dict(te_read_bytes=3 * 4352 - 1), dict(te_row_hits=1), dict(te_read_ranges=3)):
            with self.assertRaises(ValueError):
                perf.compare(self.recording("cold", lambda j, p, i: p["counters"].update(bad), option=flag))

    def test_primary_profile_requires_its_own_encoder_on_both_sides(self):
        path = self.recording()
        self.assertTrue(perf.compare(path)["primary_profile"])
        for arm in "AB":
            for i in range(5):
                job = arm + str(i)
                data = json.loads((self.root / job).read_text(encoding="utf-8"))
                data["performance"]["encoder_type"] = "Q3_K"
                self.save(job, data)
        with self.assertRaises(ValueError):
            perf.compare(path)
        spec = json.loads(path.read_text(encoding="utf-8"))
        self.save("recording", dict(spec, encoder_type="Q3_K"))
        self.assertFalse(perf.compare(path)["primary_profile"])

    def test_profile_needs_all_three_verified_components(self):
        path = self.recording()
        for arm in "AB":
            for i in range(5):
                name = arm + str(i)
                data = json.loads((self.root / name).read_bytes())
                del data["performance"]["klein_9b_components"]
                self.save(name, data)
        self.assertFalse(perf.compare(path)["primary_profile"])
        with self.assertRaises(ValueError):
            perf.compare(self.recording(change=lambda j, p, i: p.update(klein_9b_components=False)))

    def test_pixel_or_profile_change(self):
        for change in (lambda j,p,i: j["result"].update(images=[frame("b", (7,8,10))]),
                       lambda j,p,i: p.update(stored_type="Q4_0"),
                       lambda j,p,i: p["counters"].update(attempts=2),
                       lambda j,p,i: p.update(previous_request_sha256=""),
                       lambda j,p,i: p["options"].update(PS5SD_APR=0)):
            with self.assertRaises(ValueError):
                perf.compare(self.recording(change=change))

    def test_invalid_prior_and_changed_wire_bytes(self):
        with self.assertRaises(ValueError):
            perf.compare(self.recording(same=True))
        path = self.recording()
        with (self.root / "request").open("ab") as f:
            f.write(b" ")
        with self.assertRaises(ValueError):
            perf.compare(path)

    def test_pair_needs_identical_wire_bytes_even_when_both_hashes_are_valid(self):
        for name, field in (("request", "request_sha256"), ("previous", "previous_request_sha256")):
            with self.subTest(field=field):
                path = self.recording()
                spec = json.loads(path.read_bytes())
                raw = (self.root / name).read_bytes() + b" "
                (self.root / "resaved").write_bytes(raw)
                spec["pairs"][0]["B"][field.removesuffix("_sha256")] = "resaved"
                self.save("recording", spec)
                item = json.loads((self.root / "B0").read_bytes())
                item["performance"][field] = hashlib.sha256(raw).hexdigest().upper()
                self.save("B0", item)
                with self.assertRaises(ValueError):
                    perf.compare(path)

    def test_buffered_header_comparison_requires_equivalent_cold_scans(self):
        flag = "PS5SD_GGUF_BUFFERED"
        cold = perf.compare(self.recording("cold", option=flag))
        self.assertTrue(cold["accepted"])
        self.assertEqual(cold["medians"]["A"]["load_counters.gguf_buffered_skips"], 0)
        self.assertEqual(cold["medians"]["B"]["load_counters.gguf_seeks"], 0)
        with self.assertRaises(ValueError):
            perf.compare(self.recording("warm", option=flag))
        for key in ("gguf_scans", "gguf_skipped_bytes", "gguf_buffered_skips"):
            def change(j, p, i):
                p["load_counters"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                perf.compare(self.recording("cold", change, option=flag))

    def test_id_reuse_requires_equivalent_demand_and_verification(self):
        flag = "PS5SD_APR_REUSE_ID"
        for scenario in ("cold", "warm", "edit"):
            self.assertTrue(perf.compare(self.recording(scenario, option=flag))["accepted"])
        for key in ("apr_resolves", "apr_reuses", "apr_page_checks", "apr_delivered_bytes"):
            with self.subTest(key=key):
                def change(j, p, i):
                    p["counters"][key] = 0
                with self.assertRaises(ValueError):
                    perf.compare(self.recording(change=change, option=flag))

    def test_retained_window_needs_fewer_reads_not_less_validation(self):
        flag = "PS5SD_APR_CACHE_MIB"
        for scenario in ("cold", "warm", "edit"):
            result = perf.compare(self.recording(scenario, option=flag))
            self.assertTrue(result["accepted"])
            self.assertEqual(result["option_value"], 8)
        for changes in (dict(apr_bytes=32768), dict(apr_bytes=49152),
                        dict(apr_page_checks=1), dict(apr_delivered_bytes=1)):
            def changed(j, p, i):
                p["counters"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                perf.compare(self.recording(change=changed, option=flag))
        path = self.recording(option=flag)
        spec = json.loads(path.read_bytes())
        for size in (None, True, 0, 1, 7, 8.0, 15, 16, 136):
            self.save("recording", dict(spec, cache_mib=size))
            with self.subTest(size=size), self.assertRaises(ValueError):
                perf.compare(path)

    def test_idle_only_win_and_zero_usage(self):
        def idle(j, p, i):
            p.update(job_us=100, ready_to_job_us=5)
        self.assertFalse(perf.compare(self.recording("cold", idle))["accepted"])
        zero = lambda j,p,i: p["counters"].update(photo_hits=int(i > 0))
        self.assertFalse(perf.compare(self.recording(change=zero))["accepted"])

    def test_malformed_reports_rejected_before_comparison(self):
        for key, value in (("schema", True), ("level", True), ("options", []),
                           ("load_counters", None), ("memory", "broken"), ("input", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                perf.compare(self.recording("cold", lambda j, p, i: p.update({key: value})))

    def test_inconsistent_or_invalid_times_cannot_win(self):
        for scenario, invalid in (
                ("cold", dict(job_us=-34, process_elapsed_us=1)),
                ("cold", dict(job_us=0, process_elapsed_us=35)),
                ("cold", dict(discovery_us=-4)),
                ("warm", dict(job_us=5.1)),
                ("warm", dict(stages_us={"sampling": 10500})),
                ("edit", dict(process_elapsed_us=15))):
            with self.subTest(scenario=scenario, invalid=invalid), self.assertRaises(ValueError):
                perf.compare(self.recording(scenario, lambda j, p, i: p.update(invalid)))

    def test_image_parameters_have_exact_json_types(self):
        for values in (dict(batch=True), dict(init_image=0), dict(loras=False), dict(references=False),
                       dict(seed=5.0), dict(width=4.0), dict(steps=0), dict(hires=None)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                perf.compare(self.recording("cold", lambda j, p, i: p["input"].update(values)))
        for values in (dict(load_index=True), dict(image_job=1.0), dict(steps_us=[-1]),
                       dict(steps_us=[50, 41]), dict(steps_us="bad"), dict(steps_us=[0]*257)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                perf.compare(self.recording("cold", lambda j, p, i: p.update(values)))

    def test_request_must_match_native_job_even_with_valid_hashes(self):
        for values in (dict(batch_count=True), dict(repeat=1.0), dict(width=4.0),
                       dict(init_image="data"), dict(mask_image="mask"), dict(control_image="control"),
                       dict(hires={"enabled": True})):
            with self.subTest(values=values), self.assertRaises(ValueError):
                perf.compare(self.recording("cold", fields=values))
        valid = dict(batch_count=1, repeat=1, hires={"enabled": False})
        self.assertTrue(perf.compare(self.recording(fields=valid))["accepted"])

    def test_base_profile_checks_native_lora_in_job_and_warmup(self):
        for key in ("lora", "loras"):
            adapter = {key: [dict(path="styles/test.safetensors", multiplier=1)]}
            for where in ("fields", "warmup"):
                with self.subTest(key=key, where=where), self.assertRaises(ValueError):
                    perf.compare(self.recording("warm", **{where: adapter}))

    def test_separate_packaged_adapter_series(self):
        adapters = [dict(path="styles/test.safetensors", multiplier=1)]
        for scenario in ("cold", "warm", "edit"):
            with self.subTest(scenario=scenario):
                path = self.recording(scenario, fields=dict(lora=adapters), lora_count=1)
                result = perf.compare(path)
                self.assertTrue(result["accepted"] and result["pixels_identical"])
                self.assertEqual(result["lora_count"], 1)
                self.assertFalse(result["primary_profile"])
                self.assertNotIn("test.safetensors", json.dumps(result))
        self.assertEqual(perf.compare(self.recording())["lora_count"], 0)

    def test_packaged_adapter_series_must_match(self):
        one = dict(path="styles/test.safetensors", multiplier=1)
        fields = dict(lora=[one])
        for bad in ([], [dict(one, multiplier=0.5)], [dict(one, path="other.safetensors")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                perf.compare(self.recording(fields=fields, warmup=dict(lora=bad), lora_count=1))
        with self.assertRaises(ValueError):
            perf.compare(self.recording("cold", fields=fields, lora_count=1,
                                        change=lambda j, p, i: p["input"].update(loras=0)))
        with self.assertRaises(ValueError):
            perf.compare(self.recording("cold", fields=dict(lora=[one, one]), lora_count=2))
        with self.assertRaises(ValueError):
            perf.compare(self.recording("cold", fields=fields, lora_count=1, option="PS5SD_KLEIN_CONDITION"))

    def test_adapter_shape_and_numeric_limits(self):
        item = dict(path="style/тест.safetensors")
        self.assertEqual(perf.adapter_settings(dict(lora=[item])), ((item["path"], 1),))
        for bad in (None, {}, "test", [item, item], [dict(item, unrelated=True)],
                    [dict(path="dir/../x")], [dict(path="/x")], [dict(path="a\\b")],
                    [dict(path="name\0suffix")], [dict(path="")], [dict(path="sub//name")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                perf.adapter_settings(dict(lora=bad))
        for scale in (True, None, "1", 0, float("nan"), float("inf"), -1e39, 1e-49):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                perf.adapter_settings(dict(lora=[dict(item, multiplier=scale)]))
        path = self.recording()
        spec = json.loads(path.read_bytes())
        for count in (False, 0.0, -1, "0"):
            self.save("recording", dict(spec, lora_count=count))
            with self.subTest(count=count), self.assertRaises(ValueError):
                perf.compare(path)

    def test_different_adapters_between_pairs_cannot_be_pooled(self):
        fields = dict(lora=[dict(path="one.safetensors", multiplier=1)])
        path = self.recording("cold", fields=fields, lora_count=1)
        changed = json.loads((self.root / "request").read_bytes())
        changed["lora"][0]["multiplier"] = 0.75
        digest = self.save("other", changed)
        spec = json.loads(path.read_bytes())
        for arm in "AB":
            item = spec["pairs"][2][arm]
            item["request"] = "other"
            job = json.loads((self.root / item["job"]).read_bytes())
            job["performance"]["request_sha256"] = digest
            self.save(item["job"], job)
        self.save("recording", spec)
        with self.assertRaises(ValueError):
            perf.compare(path)


    def test_invalid_preset_label(self):
        path = self.recording()
        spec = json.loads(path.read_bytes())
        for label in (None, {}, " "):
            self.save("recording", dict(spec, preset=label))
            with self.subTest(label=label), self.assertRaises(ValueError):
                perf.compare(path)

    def test_corrupt_png_even_when_pixels_can_be_decoded(self):
        def damaged(job, report, index):
            image = job["result"]["images"][0]
            raw = bytearray(base64.b64decode(image["b64_json"]))
            if cut:
                del raw[-cut:]
            else:
                raw[-13] ^= 1  # final byte of IDAT CRC
            image["b64_json"] = base64.b64encode(raw).decode()

        for cut in (12, 1, 0):
            with self.subTest(cut=cut), self.assertRaises((ValueError, SyntaxError, OSError)):
                perf.compare(self.recording(change=damaged))

    def test_warmup_must_match_reference_preparation(self):
        for warmup in (dict(ref_image_args="resize_before_vae=false"),
                       dict(batch_count=2), dict(hires={"enabled": True}), dict(hires=True)):
            with self.subTest(warmup=warmup), self.assertRaises(ValueError):
                perf.compare(self.recording(warmup=warmup))

    def test_overlap_file_identity_and_partial_trace(self):
        path = self.root / "weights.trace"
        events = ("PS5SD1 1\nS 0 0 2\nR 1 4 8\nA 1 0 16384\nH 2 0 16384\n"
                  "S 0 1 2\nR 1 8 8\nR 2 4 8\nA 1 0 16384\n")
        path.write_text(events + "END 8 0\n", encoding="ascii")
        report = perf.trace(path)
        self.assertEqual(report["repeated_across_segments_bytes"], 4)
        self.assertEqual(report["repeated_apr_bytes"], 16384)
        self.assertEqual(report["distinct_required_bytes"], 20)
        self.assertEqual(report["unused_apr_page_bytes"], 0)
        self.assertEqual(report["by_file"][0]["repeated_apr_bytes"], 16384)
        # One speculative file page was never consumed. Do not mask it
        # with a request for the same offset in a different file.
        path.write_text(events + "H 3 0 16384\nEND 9 0\n", encoding="ascii")
        report = perf.trace(path)
        self.assertEqual(report["unused_apr_page_bytes"], 16384)
        self.assertEqual(report["by_file"][2]["segment_uses"], 0)
        for end in ("", "END 8 1\n", "END 7 0\n"):
            path.write_text(events + end, encoding="ascii")
            with self.assertRaises(ValueError):
                perf.trace(path)


if __name__ == "__main__":
    unittest.main()
