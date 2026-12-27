#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read recorded jobs or one APR trace. No network, generation or repacking."""
import argparse
import base64
import collections
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import sys


def require(condition, why):
    if not condition:
        raise ValueError(why)


def covered(spans):
    end = total = 0
    for at, stop in sorted(spans):
        if stop > end:
            total += stop - max(at, end)
            end = stop
    return total


def footprint(spans):
    """Union of all page-aligned requests, measured per immutable file."""
    return covered([(a // 16384 * 16384, (b + 16383) // 16384 * 16384) for a, b in spans])


def file_detail(file_id, requests, transfers, passes):
    distinct = covered(requests)
    fetched = covered(transfers)
    # A page may be read for the next segment. Account for all requests
    # before classifying a page as unused, including the final segment.
    never_used = footprint(requests + transfers) - footprint(requests)
    submitted = sum(b-a for a,b in transfers)
    return dict(file_id=file_id, commands=len(transfers), apr_bytes=submitted,
                distinct_required_bytes=distinct, repeated_apr_bytes=submitted - fetched,
                unused_apr_page_bytes=never_used,
                segment_uses=len(passes), max_segment_required_bytes=max(map(covered, passes), default=0),
                repeated_across_segments_bytes=sum(map(covered, passes)) - distinct,
                discontinuities=sum(prev_end != next_at for (_, prev_end), (next_at, _)
                                    in zip(transfers, transfers[1:])))


def trace(path):
    counters = collections.Counter()
    requested = collections.defaultdict(list)
    by_segment = collections.defaultdict(list)
    reads = collections.defaultdict(list)
    rows = segments = 0
    with path.open(encoding="ascii") as f:
        tag, job = f.readline().split()
        require(tag == "PS5SD1" and int(job) > 0, "missing trace header")
        for line in f:
            if line.startswith("END "):
                _, count, dropped = line.split()
                require(int(count) == rows and int(dropped) == 0 and not f.read(), "incomplete trace")
                break
            event, file_id, offset, length = line.split()
            file_id, offset, length = int(file_id), int(offset), int(length)
            require(rows < 262144 and 0 <= file_id < 2**32 and 0 <= offset < 2**64 and
                    0 < length < 2**64 - offset, "invalid weight range")
            rows += 1
            if event == "S":
                require(offset < length, "invalid segment")
                segments += 1
                continue
            require(event in ("R", "H", "A"), "unknown event")
            span = (offset, offset + length)
            if event == "R":
                requested[file_id].append(span)
                by_segment[segments, file_id].append(span)
                counters["requested_bytes"] += length
            else:
                require(offset % 16384 == 0 and length % 16384 == 0 and length <= 8 << 20,
                        "invalid APR window")
                reads[file_id].append(span)
                counters["apr_bytes"] += length
                counters["commands"] += 1
                if event == "H":
                    counters["hint_bytes"] += length
        else:
            raise ValueError("unfinished trace")
    require(requested and reads, "no APR traffic in trace")
    unique = sum(covered(x) for x in requested.values())
    fetched = sum(covered(x) for x in reads.values())
    per_segment = sum(covered(x) for x in by_segment.values())
    page_min = sum(map(footprint, by_segment.values()))
    passes = collections.defaultdict(list)
    for (_, file_id), spans in by_segment.items():
        passes[file_id].append(spans)
    details = [file_detail(k, requested[k], reads[k], passes[k]) for k in sorted(requested.keys() | reads.keys())]
    return dict(counters, job=int(job), segments=segments, files=len(details), by_file=details,
                unused_apr_page_bytes=sum(row["unused_apr_page_bytes"] for row in details),
                distinct_required_bytes=unique, segment_required_bytes=per_segment,
                repeated_across_segments_bytes=per_segment - unique,
                repeated_apr_bytes=counters["apr_bytes"] - fetched,
                aligned_segment_footprint=page_min,
                transfer_to_demand=round(counters["apr_bytes"] / counters["requested_bytes"], 5))


def pixels(image):
    from PIL import Image
    raw = base64.b64decode(image, validate=True)
    # A PNG decoder can return every pixel even after a truncated IEND
    # or a damaged IDAT checksum. Verify the container before accepting it.
    require(raw.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"), "missing PNG end marker")
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG",)) as png:
            require(png.mode in ("RGB", "RGBA") and not getattr(png, "is_animated", False),
                    "expected one RGB or RGBA PNG")
            require(raw[24] == 8 and png.width * png.height <= 4096 * 4096, "unsupported PNG")
            png.verify()
        with Image.open(io.BytesIO(raw), formats=("PNG",)) as png:
            png.load()
            # Metadata, compression and PNG filters need not match.
            return png.size, png.mode, hashlib.sha256(png.tobytes()).digest()
    except (SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("invalid PNG") from error


def json_at(root, value, expected=None):
    path = (root / value).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), "job outside recording directory")
    raw = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest().upper() == expected, "request bytes do not match this job")
    data = json.loads(raw.decode("utf-8-sig"))
    require(isinstance(data, dict), "expected a JSON object for a job or request")
    return data


EVIDENCE = {
    "PS5SD_LOAD_WAKE": "load_wake_groups",
    "PS5SD_GGUF_BUFFERED": "gguf_buffered_skips",
    "PS5SD_APR_SEGMENT": "apr_hint_hits",
    "PS5SD_APR_REUSE_ID": "apr_id_reuses",
    "PS5SD_APR_CACHE_MIB": "apr_cache_hits",
    "PS5SD_APR_UMA_SMALL": "uma_small_bytes",
    "PS5SD_KLEIN_ROWS": "te_rows_avoided",
    "PS5SD_KLEIN_TE": "te_unused_layers",
    "PS5SD_KLEIN_CONDITION": "disk_condition_hits",
    "PS5SD_PHOTO_CACHE": "photo_hits",
    "PS5SD_PHASE_MEMORY": "evicted_blocks",
    "GGML_VK_EARLY_SUBMIT": "vk_early_submits",
}


def validate_timing(perf):
    # JobReport records unsigned microseconds on the same steady clock.
    # A positive total can otherwise hide a negative job or a bogus idle gap.
    for key in ("job_us", "model_load_us", "discovery_us", "process_to_ready_us",
                "ready_to_job_us", "process_elapsed_us"):
        value = perf[key]
        require(type(value) is int and 0 <= value < 2**64, f"invalid {key}")
    require(perf["job_us"] > 0 and perf["process_to_ready_us"] > 0, "missing job or startup time")
    require(perf["process_elapsed_us"] == perf["process_to_ready_us"] +
            perf["ready_to_job_us"] + perf["job_us"], "inconsistent process time")
    if "stages_us" in perf:
        # Only the outer stages partition the job. Inner timers overlap.
        stages = perf["stages_us"]
        require(all(type(t) is int and t >= 0 for t in stages.values()) and
                sum(stages.values()) == perf["job_us"], "inconsistent stage times")
    if "steps_us" in perf:
        steps = perf["steps_us"]
        require(isinstance(steps, list) and len(steps) <= 256 and
                all(type(t) is int and t >= 0 for t in steps) and
                sum(steps) <= perf["job_us"], "inconsistent sampling intervals")


def native_request(body):
    # JSON booleans and floats compare equal to 0/1 in Python. Require
    # actual integers on both sides of the request/report comparison.
    hires = body.get("hires", {})
    return (type(body.get("prompt")) is str and body["prompt"].strip() and
            all(type(body.get(k)) is int and body[k] > 0 for k in ("width", "height")) and
            all(type(body.get(k, 1)) is int and body.get(k, 1) == 1 for k in ("repeat", "batch_count")) and
            not any(body.get(k) for k in ("init_image", "mask_image", "control_image")) and
            isinstance(hires, dict) and hires.get("enabled", False) is False)


def adapter_settings(body):
    # The native API uses singular "lora". Keep names private, even on errors.
    items = body.get("lora", [])
    require("loras" not in body and isinstance(items, list), "expected native lora array")
    settings = {}
    for item in items:
        require(isinstance(item, dict) and set(item) <= {"path", "multiplier"}, "invalid LoRA entry")
        name, scale = item.get("path"), item.get("multiplier", 1)
        require(isinstance(name, str) and name not in settings and
                not any(part in ("", ".", "..") for part in name.split("/")) and
                not re.search(r"[\\:\x00-\x1f\x7f]", name), "expected distinct relative LoRA paths")
        # No zero weights, non-finite numbers, boolean values or float32 overflow/underflow.
        require(type(scale) in (int, float) and 1.1754943508222875e-38 <= abs(scale) <= 3.4028234663852886e38,
                "invalid LoRA multiplier")
        settings[name] = scale
    return tuple(settings.items())


def observation(root, record, scenario, lora_count=0):
    job = json_at(root, record["job"])
    require(job["kind"] == "img_gen" and job["status"] == "completed" and job["cancel_requested"] is False,
            "failed, incomplete or cancelled image")
    perf = job["performance"]
    require(isinstance(perf, dict), "invalid performance report")
    for section in ("input", "options", "counters", "load_counters", "memory", "stages_us"):
        require(isinstance(perf.get(section, {}), dict), f"invalid performance.{section}")
    require(all(type(perf.get(k)) is int and perf[k] == 1 for k in ("schema", "level")),
            "use schema 1 counters without trace I/O for timing")
    require(all(type(value) is int for value in perf.get("options", {}).values()), "invalid switch value")
    validate_timing(perf)
    p, c = perf["input"], perf["counters"]
    require(perf.get("request_sha256"), "missing request fingerprint")
    request = json_at(root, record["request"], perf["request_sha256"])
    require(native_request(request), "expected one native text or reference request")
    require(all(type(perf.get(k)) is int and perf[k] > 0 for k in ("image_job", "load_index")),
            "invalid job or model load index")
    require(all(type(p.get(k)) is int for k in ("width", "height", "seed", "batch", "steps", "sampler",
                                                "scheduler", "references", "loras")) and p["steps"] > 0 and
            p.get("init_image") is False and p.get("hires") is False, "invalid image job parameters")
    require(perf.get("steps_truncated") is False, "incomplete step data")
    require(perf.get("family") in ("FLUX.2 Klein 9B", "FLUX.2 Klein 4B") and
            perf.get("options", {}).get("PS5SD_PKG_ONLY") == 1 and
            all(re.fullmatch("[0-9A-F]{64}", perf.get(field, ""))
                for field in ("package_sha256", "preset_sha256")),
            "a sealed packaged Klein preset is required")
    require(type(request["seed"]) is int and p["seed"] >= 0 and p["seed"] == request["seed"] and p["batch"] == 1 and
            p["width"] == request["width"] and p["height"] == request["height"], "fixed parameters required")
    require(c["attempts"] == 1 and c["apr_wait_errors"] == c["apr_fallbacks"] == 0, "fallback or retry")
    require(len(job["result"]["images"]) == 1 and job["result"]["output_format"] == "png", "one PNG required")
    image = pixels(job["result"]["images"][0]["b64_json"])
    require(image[0] == (p["width"], p["height"]), "PNG dimensions differ from request")
    refs = request.get("ref_images", [])
    require(isinstance(refs, list) and p["references"] == len(refs) <= 1 and
            all(isinstance(ref, str) and ref for ref in refs), "reference count mismatch")
    adapters = adapter_settings(request)
    require(p["loras"] == len(adapters) == lora_count, "LoRA count differs from recording or job")
    require((scenario == "edit") == (p["references"] > 0), "scenario mismatch")
    if scenario == "cold":
        require(perf["image_job"] == perf["load_index"] == 1,
                "not the first image on the first load")
        require(not any(perf.get("load_counters", {}).get(k) for k in ("apr_wait_errors", "apr_fallbacks")),
                "fallback while loading model")
        duration = perf["process_elapsed_us"]
        prior = None
    else:
        require(perf["image_job"] > 1, "warm and edit recordings require a warm-up")
        require(perf.get("previous_request_sha256"), "no confirmed warm-up on this load")
        prior = json_at(root, record["previous_request"], perf["previous_request_sha256"])
        require(native_request(prior) and prior["width"] == request["width"] and
                prior["height"] == request["height"],
                "warm-up must use one image at the same native size")
        require(adapter_settings(prior) == adapters, "warm-up used different LoRA settings")
        require(prior["prompt"] != request["prompt"], "change the instruction after warm-up")
        if scenario == "warm":
            require(not prior.get("ref_images"), "use a text-only warm-up")
        else:
            require(prior.get("ref_images") == refs and
                    prior.get("ref_image_args") == request.get("ref_image_args"),
                    "repeat the reference and preparation settings after warm-up")
        duration = perf["job_us"]
    return duration, image, request, perf, job["id"], prior, adapters


def compare(path):
    root = path.resolve().parent
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(spec, dict) and isinstance(spec.get("preset"), str) and spec["preset"].strip(),
            "expected a recording with a named preset")
    scenario = spec["scenario"]
    require(scenario in ("cold", "warm", "edit"), "unknown scenario")
    require(isinstance(spec["pairs"], list) and len(spec["pairs"]) == 5, "record five A/B pairs per preset and scenario")
    flag = spec["option"]
    require(flag in EVIDENCE, "choose one measured switch")
    require(flag != "PS5SD_GGUF_BUFFERED" or scenario == "cold", "record header scans on cold startup")
    require(flag != "PS5SD_PHOTO_CACHE" or scenario == "edit", "photo cache requires a repeated edit")
    option_value = 1
    if flag == "PS5SD_APR_CACHE_MIB":
        option_value = spec.get("cache_mib")
        require(type(option_value) is int and option_value in range(8, 129, 8),
                "expected cache_mib in 8 MiB increments from 8 through 128")
    lora_count = spec.get("lora_count", 0)
    require(type(lora_count) is int and lora_count >= 0, "expected a nonnegative integer lora_count")
    require(not lora_count or flag != "PS5SD_KLEIN_CONDITION", "conditioning reuse requires a base recording")
    times = {"A": [], "B": []}
    metrics = {arm: collections.defaultdict(list) for arm in "AB"}
    signatures, models, seen = set(), set(), set()
    gains, active_gains, evidence = [], [], []
    baseline = last_order = None
    for i, pair in enumerate(spec["pairs"], 1):
        order = pair["order"]
        require(order in ("AB", "BA") and order != last_order, "alternate AB and BA")
        last_order = order
        ta, pa, ra, a, id_a, prev_a, adapters = observation(root, pair["A"], scenario, lora_count)
        tb, pb, rb, b, id_b, prev_b, _ = observation(root, pair["B"], scenario, lora_count)
        require(a["request_sha256"] == b["request_sha256"] and ra == rb and a["input"] == b["input"],
                f"pair {i} has different request bytes or generation settings")
        require(prev_a == prev_b and a["image_job"] == b["image_job"] and a["load_index"] == b["load_index"] and
                (scenario == "cold" or a["previous_request_sha256"] == b["previous_request_sha256"]),
                f"pair {i} has different warm-ups or model load order")
        require(pa == pb, f"pair {i} has different decoded pixels")
        for arm, jid, perf in (("A", id_a, a), ("B", id_b, b)):
            require(jid and jid not in seen, "duplicate job id")
            seen.add(jid)
            models.add((perf["family"], perf["preset_sha256"], perf["package_sha256"],
                        perf["stored_type"], perf["encoder_type"], perf.get("klein_9b_components") is True))
            for category in ("counters", "stages_us", "memory"):
                for key, value in perf.get(category, {}).items():
                    require(type(value) is int and value >= 0, "invalid performance sample")
                    metrics[arm][category + "." + key].append(value)
            if scenario == "cold":
                for key, value in perf.get("load_counters", {}).items():
                    require(type(value) is int and value >= 0, "invalid model load sample")
                    metrics[arm]["load_counters." + key].append(value)
                for key in ("model_load_us", "discovery_us", "process_to_ready_us", "ready_to_job_us"):
                    metrics[arm][key].append(perf[key])
        if flag == "PS5SD_GGUF_BUFFERED":
            # The title emits a sparse load_counters map. A zero is omitted.
            left, right = (job.get("load_counters", {}) for job in (a, b))
            for key in ("gguf_scans", "gguf_skipped_bytes"):
                require(left.get(key, 0) == right.get(key, 0) > 0, f"pair {i} has different or absent {key}")
            require(not left.get("gguf_buffered_skips") and
                    left.get("gguf_seeks", 0) == right.get("gguf_seeks", 0) + right.get("gguf_buffered_skips", 0),
                    "inconsistent GGUF skip counts")
            require(not any(job["counters"].get("gguf_scans") for job in (a, b)),
                    "header discovery continued during the image job")
        if flag in ("PS5SD_APR_REUSE_ID", "PS5SD_APR_CACHE_MIB"):
            # Never score a gain achieved by delivering less data or skipping verification.
            def total(job, name):
                load = job.get("load_counters", {}).get(name, 0) if scenario == "cold" else 0
                return job["counters"][name] + load
            for key in ("apr_page_checks", "apr_delivered_bytes"):
                require(total(a, key) == total(b, key) > 0, f"pair {i} has different or absent {key}")
            if flag == "PS5SD_APR_CACHE_MIB":
                require(total(a, "apr_cache_hits") == 0 and total(b, "apr_bytes") < total(a, "apr_bytes"),
                        "the cache must reduce APR transfers against an uncached baseline")
            else:
                for job in (a, b):
                    require(job["options"].get("PS5SD_APR_SEGMENT") == 1, "ID reuse requires the segment reader")
                    require(total(job, "apr_id_reuses") <= total(job, "apr_reuses"), "more ID hits than reader hits")
                saved = total(b, "apr_id_reuses")
                require(total(a, "apr_id_reuses") == 0 and
                        total(a, "apr_resolves") == total(b, "apr_resolves") + saved,
                        "inconsistent APR resolution counts")
        if flag == "PS5SD_KLEIN_ROWS":
            for job in (a, b):
                c = job["counters"]
                require(job["options"].get("PS5SD_STREAM_EMBED") == 1, "row streaming must be enabled")
                require(c["te_unique_rows"] == c["te_read_ranges"] + c["te_rows_avoided"] and
                        c["te_row_hits"] <= c["te_rows_avoided"] and
                        c["te_read_bytes"] == 4352 * (c["te_unique_rows"] - c["te_row_hits"]),
                        "inconsistent Q8_0 row accounting")
            require(a["counters"]["te_rows_avoided"] == 0, "row optimization already active in baseline")
        exercised = b["counters"][EVIDENCE[flag]]
        if scenario == "cold":
            exercised += b.get("load_counters", {}).get(EVIDENCE[flag], 0)
        evidence.append(exercised)
        opts_a, opts_b = dict(a["options"]), dict(b["options"])
        require(opts_a.pop(flag, 0) == 0 and opts_b.pop(flag, 0) == option_value,
                "expected option off in A, configured value in B")
        require(opts_a == opts_b and (baseline is None or opts_a == baseline), "other options differ")
        baseline = opts_a
        times["A"].append(ta)
        times["B"].append(tb)
        gains.append(ta - tb)
        # A late HTTP client must not make an unchanged title appear faster.
        idle = a["ready_to_job_us"] - b["ready_to_job_us"] if scenario == "cold" else 0
        active_gains.append(ta - tb - idle)
        signatures.add((a["input"]["width"], a["input"]["height"], a["input"]["steps"],
                        a["input"]["sampler"], a["input"]["scheduler"], adapters))
    require(len(models) == 1, "preset, executable, package or fixed settings changed")
    family, preset_sha, package_sha, stored, encoder, components = next(iter(models))
    require(stored and encoder, "missing denoiser or encoder type")
    if "BF16" in spec["preset"].upper():
        require(stored == "BF16", "expected BF16 denoiser")
    primary_weights = family == "FLUX.2 Klein 9B" and stored == "BF16"
    # A preset label is not evidence of the text encoder's weight format.
    # An explicitly named alternative remains a separate recording.
    expected_encoder = spec.get("encoder_type", "Q8_0" if primary_weights else encoder)
    require(expected_encoder and expected_encoder == encoder, "recorded text encoder differs from target")
    if flag == "PS5SD_KLEIN_ROWS":
        require(encoder == "Q8_0", "expected Q8_0 text encoder")
    require(family.lower() in spec["preset"].lower(), "the recording is from a different Klein family")
    require(len(signatures) == 1, "record each size, sampler and LoRA configuration separately")
    a, b = (statistics.median(times[arm]) for arm in "AB")
    gain = statistics.median(gains)
    noise = statistics.median([abs(x - a) for x in times["A"]])
    wins = sum(d > 0 for d in gains)
    if scenario == "cold":
        # The title omits zero-valued load counters. Retain all five samples,
        # including a zero baseline for a new path and wholly eliminated work.
        load_keys = {key for series in metrics.values() for key in series if key.startswith("load_counters.")}
        for series in metrics.values():
            for key in sorted(load_keys):
                series[key].extend([0] * (5 - len(series[key])))
    medians = {arm: {k: statistics.median(values) for k, values in series.items() if len(values) == 5}
               for arm, series in metrics.items()}
    return dict(preset=spec["preset"], scenario=scenario, option=flag, option_value=option_value,
                median_a_us=a, median_b_us=b,
                median_paired_gain_us=gain, baseline_mad_us=noise, wins=wins, pixels_identical=True,
                family=family, preset_sha256=preset_sha, package_sha256=package_sha,
                stored_type=stored, encoder_type=encoder, klein_9b_components=components,
                lora_count=lora_count,
                primary_profile=not lora_count and components and primary_weights and encoder == "Q8_0",
                medians=medians,
                exercised_by=EVIDENCE[flag], counts=evidence,
                active_gain_us=statistics.median(active_gains),
                accepted=(wins >= 4 and gain > noise and b < a and
                          statistics.median(active_gains) > noise and
                          sum(d > 0 for d in active_gains) >= 4 and all(x > 0 for x in evidence)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["trace", "compare"])
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        result = (trace if args.command == "trace" else compare)(args.input)
    except (OSError, ValueError, KeyError, TypeError, ImportError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("accepted", True) else 1


if __name__ == "__main__":
    sys.exit(main())
