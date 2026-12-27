// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace ps5sd {

// One file, one reporting thread, N existing workers. The predicate also
// covers completion before the progress thread reaches its first wait.
class LoadCompletion {
    std::mutex mutex;
    std::condition_variable ready;
    unsigned remaining;
    uint64_t completed = 0;
public:
    explicit LoadCompletion(unsigned workers) : remaining(workers) {}

    void finish(uint64_t timestamp) {
        std::lock_guard<std::mutex> hold(mutex);
        if (!--remaining) {
            completed = timestamp;
            ready.notify_one();
        }
    }

    bool wait(std::chrono::milliseconds period) {
        std::unique_lock<std::mutex> lock(mutex);
        return ready.wait_for(lock, period, [&] { return remaining == 0; });
    }

    // Only the joining thread reads the timestamp, after all joins.
    uint64_t tail_us(uint64_t joined) const {
        return completed && joined > completed ? joined - completed : 0;
    }
};

} // namespace ps5sd
