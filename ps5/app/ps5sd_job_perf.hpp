// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "ps5sd_perf.hpp"
#include <vector>
#include <new>

namespace ps5sd {
namespace perf {

// Mutated under AsyncGenerationJob::progress_mutex. A finished job never
// references live process counters, even after the next job starts.
struct JobReport {
    enum Phase { waiting, preparing, conditioning, vae_encode, sampling, vae_decode,
                 upscaling, adetailer, saving, encoding, other, phases };
    uint64_t phase_us[phases]{};
    static constexpr Counter tracked[] = {request_bytes, apr_bytes, apr_wait_us, vk_wait_us,
                                           evicted_bytes, convert_us, backend_copy_us};
    static constexpr size_t ntracked = sizeof(tracked) / sizeof(tracked[0]);
    uint64_t per_phase[phases][ntracked]{}, previous[ntracked]{};
    uint64_t step_start = 0;
    int64_t last_step = 0, seed = -1;
    int width = 0, height = 0, references = 0, steps = 0, sampler = 0, scheduler = 0, batch = 0;
    uint32_t loras = 0;
    bool initial = false, hires = false, truncated = false;
    std::vector<uint64_t> step_us;
    uint64_t started = 0, changed = 0, elapsed = 0, process_elapsed = 0, sequence = 0;
    uint64_t discovery = 0, loading = 0, startup = 0, idle = 0;
    Phase phase = waiting;
    Totals stats{}, load_stats{};
    ModelStamp stamp;
    char request[65]{};
    bool done = false;

    static const char* name(Phase p) {
        static const char* const names[] = {"waiting", "preparing", "conditioning", "vae_encode",
            "sampling", "vae_decode", "upscaling", "adetailer", "saving", "encoding", "other"};
        return names[p];
    }

    void begin() {
        if (!enabled()) return;
        auto& s = state();
        reset();
        sequence = s.sequence.fetch_add(1) + 1;
        {
            std::lock_guard<std::mutex> guard(s.stamp_mutex);
            stamp = s.stamp;
            load_stats = s.load_stats;
        }
        discovery = s.discover.load();
        loading = s.load.load();
        started = changed = now();
        const auto ready = s.ready.load();
        if (ready && ready <= started && ready >= s.boot) {
            startup = ready - s.boot;
            idle = started - ready;
        }
        begin_trace(sequence);
        s.image_stage.store(name(waiting), std::memory_order_release);
    }

    template<class Params>
    void input(const Params& p) {
        if (!started || done) return;
        width = p.width;
        height = p.height;
        references = p.ref_images_count;
        initial = p.init_image.data != nullptr;
        loras = p.lora_count;
        seed = p.seed;
        batch = p.batch_count;
        steps = p.sample_params.sample_steps;
        sampler = static_cast<int>(p.sample_params.sample_method);
        scheduler = static_cast<int>(p.sample_params.scheduler);
        hires = p.hires.enabled;
    }

    void sample(int64_t completed) {
        if (!started || done || phase != sampling || truncated) return;
        const auto at = now();
        if (completed == 0) {
            last_step = 0;
            step_start = at;
        } else if (step_start && completed > last_step) {
            if (step_us.size() >= 256) {
                truncated = true;
                return;
            }
            try {
                step_us.push_back(at - step_start);
            } catch (const std::bad_alloc&) {
                truncated = true;
            }
            step_start = at;
            last_step = completed;
        }
    }

    void change(const char* stage) {
        if (!started || done) return;
        if (stage && !std::strcmp(stage, name(phase))) return;
        const auto at = now();
        phase_us[phase] += at - changed;
        for (size_t i = 0; i < ntracked; ++i) {
            const auto value = state().counts[tracked[i]].load(std::memory_order_relaxed);
            if (value >= previous[i]) per_phase[phase][i] += value - previous[i];
            previous[i] = value;
        }
        changed = at;
        phase = other;
        for (unsigned i = 0; stage && i < phases; ++i) {
            if (!std::strcmp(stage, name(static_cast<Phase>(i)))) {
                phase = static_cast<Phase>(i);
                break;
            }
        }
        state().image_stage.store(stage ? name(phase) : nullptr, std::memory_order_release);
    }

    void finish() {
        if (!started || done) return;
        change(nullptr);
        elapsed = changed - started;
        process_elapsed = changed - state().boot;
        end_trace();
        stats = snapshot();
        done = true;
    }

    // Called by the serial worker, including for non-image jobs. A failed
    // run or a different model invalidates the warm-up evidence.
    void remember(bool ok) const {
        if (!enabled()) return;
        auto& current = state();
        std::lock_guard<std::mutex> lock(current.stamp_mutex);
        auto& live = current.stamp;
        live.previous[0] = 0;
        if (ok && done && stamp.load_index == live.load_index &&
            !std::strcmp(stamp.preset, live.preset) && batch == 1 &&
            stats.values[attempts] == 1 && !stats.values[apr_fallbacks] && !stats.values[apr_wait_errors])
            std::memcpy(live.previous, request, sizeof(live.previous));
    }

    template<class Json>
    void append(Json& result) const {
        if (!done) return;
        auto& p = result["performance"];
        p["schema"] = 1;
        p["level"] = state().level;
        p["image_job"] = sequence;
        p["family"] = stamp.family;
        p["preset_sha256"] = stamp.preset;
        p["package_sha256"] = stamp.package;
        p["request_sha256"] = request;
        p["previous_request_sha256"] = stamp.previous;
        p["load_index"] = stamp.load_index;
        p["stored_type"] = stamp.denoiser;
        p["encoder_type"] = stamp.encoder;
        p["klein_9b_components"] = stamp.klein_9b_components;
        p["job_us"] = elapsed;
        p["process_elapsed_us"] = process_elapsed;
        p["discovery_us"] = discovery;
        p["model_load_us"] = loading;
        p["process_to_ready_us"] = startup;
        p["ready_to_job_us"] = idle;
        p["input"] = {{"width", width}, {"height", height}, {"references", references},
                      {"init_image", initial}, {"loras", loras}, {"seed", seed}, {"batch", batch},
                      {"steps", steps}, {"sampler", sampler}, {"scheduler", scheduler}, {"hires", hires}};
        p["steps_us"] = step_us;
        p["steps_truncated"] = truncated;
        for (unsigned i = 0; i < phases; ++i) {
            const auto stage = name(static_cast<Phase>(i));
            p["stages_us"][stage] = phase_us[i];
            if (phase_us[i]) {
                for (size_t j = 0; j < ntracked; ++j)
                    p["stages"][stage][counter_name(tracked[j])] = per_phase[i][j];
            }
        }
        for (unsigned i = 0; i < count; ++i) p["counters"][counter_name(i)] = stats.values[i];
        for (unsigned i = 0; i < count; ++i) {
            if (load_stats.values[i]) p["load_counters"][counter_name(i)] = load_stats.values[i];
        }
        if (stats.pool_min != UINT64_MAX) {
            p["memory"]["pool_free_min"] = stats.pool_min;
            p["memory"]["largest_free_min"] = stats.largest_min;
            p["memory"]["heap_high"] = stats.heap_high;
        }
        if (stats.available_min != UINT64_MAX) {
            p["memory"]["backend_free_min"] = stats.available_min;
            p["memory"]["runtime_peak_request"] = stats.runtime_high;
        }
        // Only numeric tuning options, never the environment or request body.
        for (const char* key : switches) {
            const char* option = std::getenv(key);
            if (option) p["options"][key] = std::atoi(option);
        }
    }
};

} // namespace perf
} // namespace ps5sd
