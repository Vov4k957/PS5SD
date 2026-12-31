# Host-side tests for the parts of ps5/app that have no console code, built on
# the PC against stable-diffusion.cpp's library (CPU only):
#
#   cmake -S ps5/app/tests -B build/app-tests -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/app-tests && ctest --test-dir build/app-tests
#
# SD_DIR may point at a patched copy of stable-diffusion.cpp (its ggml
# submodule checked out); the default is the submodule.
cmake_minimum_required(VERSION 3.20)
project(ps5sd_app_tests CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/stable-diffusion.cpp" CACHE PATH
    "stable-diffusion.cpp source tree")
set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SD_WEBP OFF CACHE BOOL "" FORCE)
set(SD_WEBM OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
add_subdirectory("${SD_DIR}" sd EXCLUDE_FROM_ALL)

enable_testing()
add_executable(test_gen_args test_gen_args.cpp ../gen_args.cpp)
target_include_directories(test_gen_args PRIVATE ..)
target_link_libraries(test_gen_args PRIVATE stable-diffusion)
add_test(NAME gen_args COMMAND test_gen_args)

add_executable(test_models test_models.cpp ../models.cpp ../net_family.cpp ../lora_info.cpp ../download_core.cpp)
target_include_directories(test_models PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME models COMMAND test_models)

# A LoRA's info file and preview, the lookup on Civitai and Hugging Face (against fakes), HTML to text, SHA-256.
add_executable(test_lora_info test_lora_info.cpp ../lora_info.cpp ../download_core.cpp)
target_include_directories(test_lora_info PRIVATE .. "${SD_DIR}/thirdparty")
target_compile_definitions(test_lora_info PRIVATE PS5SD_TEST_APP0="pkg-test")
add_test(NAME lora_info COMMAND test_lora_info)

# The network a model or LoRA is for, from its tensors (net_family.hpp).
find_package(Threads REQUIRED)
add_executable(test_net_family test_net_family.cpp ../net_family.cpp)
target_include_directories(test_net_family PRIVATE .. "${SD_DIR}/thirdparty")
target_link_libraries(test_net_family PRIVATE Threads::Threads)
add_test(NAME net_family COMMAND test_net_family)

add_executable(test_moss_edit test_moss_edit.cpp)
target_include_directories(test_moss_edit PRIVATE .. "${SD_DIR}/include")
add_test(NAME moss_edit COMMAND test_moss_edit)

# Will a run fit in memory (mem_fit.hpp).
add_executable(test_mem_fit test_mem_fit.cpp ../mem_fit.cpp)
target_include_directories(test_mem_fit PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME mem_fit COMMAND test_mem_fit)

add_executable(test_klein test_klein.cpp)
# main.cpp includes the Klein and package headers under C++20. Keep the
# library and its package_files tests on C++17, matching build-app.sh.
target_compile_features(test_klein PRIVATE cxx_std_20)
target_include_directories(test_klein PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME klein COMMAND test_klein)

# Standalone contract harness. It never starts the application or a server.
add_executable(test_chat_contract test_chat_contract.cpp ../lora_info.cpp ../download_core.cpp)
target_include_directories(test_chat_contract PRIVATE .. "${SD_DIR}/thirdparty")
target_link_libraries(test_chat_contract PRIVATE Threads::Threads)
add_test(NAME chat_contract COMMAND test_chat_contract)

# Use POSIX file descriptors and anonymous mappings. Stub the console
# calls and exercise both process-scoped reader configurations.
if(UNIX OR MINGW)
    add_executable(test_apr_reader test_apr_reader.cpp ../apr_test.cpp)
    target_include_directories(test_apr_reader PRIVATE ..)
    target_link_libraries(test_apr_reader PRIVATE Threads::Threads)
    add_test(NAME apr_reader_baseline COMMAND test_apr_reader 0)
    add_test(NAME apr_reader_reuse_id COMMAND test_apr_reader 1)
endif()

# Exercise package resolution in a directory separate from the model fixtures.
add_executable(test_package_files test_package_files.cpp ../models.cpp ../net_family.cpp ../lora_info.cpp ../download_core.cpp)
target_include_directories(test_package_files PRIVATE .. "${SD_DIR}/thirdparty")
target_compile_definitions(test_package_files PRIVATE PS5SD_TEST_APP0="pkg-test")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/package-fixtures")
add_test(NAME package_files COMMAND test_package_files WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/package-fixtures")

# An exception in a thread's body is caught there (thread_guard.hpp).
add_executable(test_thread_guard test_thread_guard.cpp)
target_include_directories(test_thread_guard PRIVATE ..)
target_link_libraries(test_thread_guard PRIVATE Threads::Threads)
add_test(NAME thread_guard COMMAND test_thread_guard)

# The fan payload's modes and steps (ps5/fan/fan_policy.h).
add_executable(test_fan_policy test_fan_policy.cpp)
target_include_directories(test_fan_policy PRIVATE ../../fan)
add_test(NAME fan_policy COMMAND test_fan_policy)

add_executable(test_sd_plan test_sd_plan.cpp ../sd_plan.cpp ../gen_args.cpp)
target_include_directories(test_sd_plan PRIVATE ..)
target_link_libraries(test_sd_plan PRIVATE stable-diffusion)
add_test(NAME sd_plan COMMAND test_sd_plan)

# AppStatus alone: no kit, no GL, no sd.cpp (what the no-display build compiles).
add_executable(test_app_status test_app_status.cpp ../app_status.cpp)
target_include_directories(test_app_status PRIVATE ..)
add_test(NAME app_status COMMAND test_app_status)

# The console's readings: ps5-exporter's metrics (a fixture from the console), the history, its JSON.
add_executable(test_console_stats test_console_stats.cpp ../console_stats.cpp ../app_status.cpp)
target_include_directories(test_console_stats PRIVATE .. "${SD_DIR}/thirdparty")
target_compile_definitions(test_console_stats PRIVATE PS5SD_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
add_test(NAME console_stats COMMAND test_console_stats)

# The downloader's pure part: URLs, destinations, the catalog, the queue file.
add_executable(test_downloads test_downloads.cpp ../download_core.cpp)
target_include_directories(test_downloads PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME downloads COMMAND test_downloads)

# The downloader against the real Hugging Face and Civitai (network; not run by
# ctest): -DPS5SD_NET_SMOKE=ON -DMBEDTLS_ROOT=<a host install of mbedTLS 3.6>.
option(PS5SD_NET_SMOKE "build smoke_downloader" OFF)
if(PS5SD_NET_SMOKE)
    set(MBEDTLS_ROOT "" CACHE PATH "mbedTLS 3.6 install prefix")
    add_executable(smoke_downloader smoke_downloader.cpp ../downloader.cpp ../https_client.cpp
                   ../download_core.cpp ../models.cpp ../net_family.cpp ../lora_info.cpp ../ftp_writer.cpp)
    target_include_directories(smoke_downloader PRIVATE .. "${SD_DIR}/thirdparty" "${MBEDTLS_ROOT}/include")
    target_link_libraries(smoke_downloader PRIVATE "${MBEDTLS_ROOT}/lib/libmbedtls.a"
                          "${MBEDTLS_ROOT}/lib/libmbedx509.a" "${MBEDTLS_ROOT}/lib/libmbedcrypto.a" Threads::Threads)
endif()

# The gallery's names and tags, and the images that are not kept (gallery_labels.hpp).
add_executable(test_gallery_labels test_gallery_labels.cpp ../gallery_labels.cpp)
target_include_directories(test_gallery_labels PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME gallery_labels COMMAND test_gallery_labels)

# The web UI's prompt history (prompt_history.hpp; header only).
add_executable(test_prompt_history test_prompt_history.cpp)
target_include_directories(test_prompt_history PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME prompt_history COMMAND test_prompt_history)

# The web UI's prompt collections (prompt_books.hpp; header only).
add_executable(test_prompt_books test_prompt_books.cpp)
target_include_directories(test_prompt_books PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME prompt_books COMMAND test_prompt_books)

# The expansion of {a|b}, __name__ and __lora__ (prompt_expand.hpp; header only).
add_executable(test_prompt_expand test_prompt_expand.cpp)
target_include_directories(test_prompt_expand PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME prompt_expand COMMAND test_prompt_expand)

# The slideshow on the TV: the list, the controller's steps, the show (slideshow.hpp, header-only).
add_executable(test_slideshow test_slideshow.cpp)
target_include_directories(test_slideshow PRIVATE ..)
add_test(NAME slideshow COMMAND test_slideshow)

# sd-server's one error shape (patches/sdcpp/0076), when SD_DIR is patched (CI applies the series).
if(EXISTS "${SD_DIR}/examples/server/api_error.cpp")
    add_executable(test_api_error test_api_error.cpp "${SD_DIR}/examples/server/api_error.cpp")
    target_include_directories(test_api_error PRIVATE "${SD_DIR}/examples/server" "${SD_DIR}/thirdparty")
    target_link_libraries(test_api_error PRIVATE Threads::Threads)
    add_test(NAME api_error COMMAND test_api_error)
endif()

# sd.cpp's text generation without a model (patches/sdcpp/0092), when SD_DIR is patched.
if(EXISTS "${SD_DIR}/src/llm_generate.h")
    add_executable(test_llm_text test_llm_text.cpp)
    target_include_directories(test_llm_text PRIVATE "${SD_DIR}/src")
    target_link_libraries(test_llm_text PRIVATE stable-diffusion)
    add_test(NAME llm_text COMMAND test_llm_text)
endif()

# The gallery's archive, streamed as a ZIP (patches/sdcpp/0086), when SD_DIR is patched.
if(EXISTS "${SD_DIR}/examples/server/zip_stream.cpp")
    add_executable(test_zip_stream test_zip_stream.cpp "${SD_DIR}/examples/server/zip_stream.cpp")
    target_include_directories(test_zip_stream PRIVATE "${SD_DIR}/examples/server" "${SD_DIR}/thirdparty")
    target_link_libraries(test_zip_stream PRIVATE Threads::Threads)
    add_test(NAME zip_stream COMMAND test_zip_stream)
endif()

# Tag completion from the user's tag files (prompt_tags.hpp).
add_executable(test_prompt_tags test_prompt_tags.cpp ../prompt_tags.cpp)
target_include_directories(test_prompt_tags PRIVATE .. "${SD_DIR}/thirdparty")
add_test(NAME prompt_tags COMMAND test_prompt_tags)

# Space on the console, the gallery's copy on a USB drive, the manifest (storage.hpp,
# usb_copy.hpp, pwa.hpp; header only). FtpSink needs ftp_writer.cpp only to link.
add_executable(test_storage test_storage.cpp ../models.cpp ../net_family.cpp ../lora_info.cpp ../download_core.cpp ../gallery_labels.cpp ../ftp_writer.cpp)
target_include_directories(test_storage PRIVATE .. "${SD_DIR}/thirdparty")
target_link_libraries(test_storage PRIVATE Threads::Threads)
add_test(NAME storage COMMAND test_storage)

# Moving the models and the LoRAs to another drive: the copy, the skip rule, the
# space check, the commit, the failures and the stop (model_move.hpp; header only).
# FtpMoveSink needs ftp_writer.cpp only to link.
add_executable(test_model_move test_model_move.cpp ../ftp_writer.cpp)
target_include_directories(test_model_move PRIVATE .. "${SD_DIR}/thirdparty")
target_link_libraries(test_model_move PRIVATE Threads::Threads)
add_test(NAME model_move COMMAND test_model_move)

# Klein files routinely exceed 4 GiB. Keep offsets and stat sizes wide
# even on 64-bit MinGW, whose default off_t is only 32 bits.
if(UNIX OR MINGW)
    get_property(host_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(host_target IN LISTS host_targets)
        if(host_target MATCHES "^test_")
            target_compile_definitions(${host_target} PRIVATE _FILE_OFFSET_BITS=64)
        endif()
    endforeach()
endif()

# Scope the MinGW test adapters to the offline units. The SDK, sd.cpp,
# ggml, network smoke target and the console never see these headers.
if(MINGW)
    foreach(host_target test_models test_lora_info test_chat_contract test_package_files test_apr_reader test_storage test_model_move)
        target_compile_options(${host_target} PRIVATE -include "${CMAKE_CURRENT_SOURCE_DIR}/mingw/files.hpp")
    endforeach()
    # The MinGW CRT does not implement POSIX modes or replace-on-rename.
    # Limit these wrappers to the token/sidecar tests.
    target_link_options(test_lora_info PRIVATE "-Wl,--wrap=open" "-Wl,--wrap=rename")
    target_include_directories(test_apr_reader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/mingw")
    foreach(host_target test_api_error test_zip_stream)
        if(TARGET ${host_target})
            target_compile_definitions(${host_target} PRIVATE _WIN32_WINNT=0x0A00)
            target_link_libraries(${host_target} PRIVATE ws2_32)
        endif()
    endforeach()
    if(TARGET test_zip_stream)
        # Resolve tools here instead of probing with POSIX shell commands
        # under cmd.exe. The in-process ZIP and HTTP tests are unconditional.
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            target_compile_definitions(test_zip_stream PRIVATE PS5SD_ZIP_PYTHON="${Python3_EXECUTABLE}")
        endif()
        find_program(PS5SD_UNZIP NAMES unzip)
        if(PS5SD_UNZIP)
            target_compile_definitions(test_zip_stream PRIVATE PS5SD_ZIP_UNZIP="${PS5SD_UNZIP}")
        elseif(EXISTS "$ENV{SystemRoot}/System32/tar.exe")
            file(TO_CMAKE_PATH "$ENV{SystemRoot}/System32/tar.exe" system_tar)
            target_compile_definitions(test_zip_stream PRIVATE PS5SD_ZIP_BSDTAR="${system_tar}")
        endif()
    endif()
    foreach(host_target test_console_stats test_storage test_model_move)
        target_include_directories(${host_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/mingw")
        target_compile_definitions(${host_target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
        target_link_libraries(${host_target} PRIVATE ws2_32)
    endforeach()
endif()
