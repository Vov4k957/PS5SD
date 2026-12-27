// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <winsock2.h>
#include <windows.h>
constexpr int RUSAGE_SELF = 0;
struct rusage {
    timeval ru_utime{}, ru_stime{};
};
inline int getrusage(int who, rusage* usage) {
    FILETIME start, end, kernel, user;
    if (who != RUSAGE_SELF || !GetProcessTimes(GetCurrentProcess(), &start, &end, &kernel, &user)) return -1;
    const auto seconds = [](FILETIME t) {
        const auto us = ((static_cast<unsigned long long>(t.dwHighDateTime) << 32) | t.dwLowDateTime) / 10;
        return timeval{static_cast<long>(us / 1000000), static_cast<long>(us % 1000000)};
    };
    usage->ru_utime = seconds(user);
    usage->ru_stime = seconds(kernel);
    return 0;
}
