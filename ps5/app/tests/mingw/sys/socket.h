// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Console statistics, storage and move tests cover parsers and local
// files only. Fail immediately if any test attempts a live connection.
#include <winsock2.h>
#include <cstdio>
#include <cstdlib>
[[noreturn]] inline int ps5sd_unexpected_socket() {
    std::fputs("unexpected network operation in offline host test\n", stderr);
    std::abort();
}
#define socket(...) ps5sd_unexpected_socket()
#define setsockopt(...) ps5sd_unexpected_socket()
