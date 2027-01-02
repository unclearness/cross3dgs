# The mobile apps consume an externally built SfM library. A successful
# link does not check the signature of a C or short-name JNI entry point.
# Record both the build inputs and the actual, stripped/merged library.
cmake_minimum_required(VERSION 3.28)

get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(sfm "${root}/libs/cross3dgs_sfm")
set(colmap "${root}/external/colmap")
set(flashsfm "${root}/external/flashsfm-vulkan")
if(SFM_PLATFORM STREQUAL "android")
    set(builder "scripts/build_android_sfm.ps1")
    set(bridge "${sfm}/jni/*"
        "${root}/android/e2e/src/main/java/org/unclearness/cross3dgs/SfmNativeBridge.kt")
elseif(SFM_PLATFORM STREQUAL "ios")
    set(builder "scripts/build_ios_sfm.sh")
else()
    message(FATAL_ERROR "Set SFM_PLATFORM to android or ios")
endif()

set(receipt "${SFM_LIBRARY}.sha256")
if(NOT EXISTS "${SFM_LIBRARY}" OR (NOT SFM_RECORD AND NOT EXISTS "${receipt}"))
    message(FATAL_ERROR "Missing SfM library or build record for ${SFM_LIBRARY}. Rebuild with ${builder}.")
endif()
if(NOT EXISTS "${colmap}/CMakeLists.txt")
    message(FATAL_ERROR "Missing COLMAP sources. Run git submodule update --init external/colmap")
endif()

# Match the source set to the actual compiled variant. A COLMAP-only
# package can be used without initializing the optional Vulkan submodule.
if(SFM_RECORD)
    if(NOT EXISTS "${SFM_BUILD}/flashsfm-enabled.txt")
        message(FATAL_ERROR "Missing SfM build configuration. Rebuild with ${builder}.")
    endif()
    file(STRINGS "${SFM_BUILD}/flashsfm-enabled.txt" with_flashsfm LIMIT_COUNT 1)
else()
    file(STRINGS "${receipt}" variant REGEX "^flashsfm=(ON|OFF)$")
    string(REPLACE "flashsfm=" "" with_flashsfm "${variant}")
endif()
if(NOT with_flashsfm MATCHES "^(ON|OFF)$")
    message(FATAL_ERROR "Missing SfM backend selection. Rebuild with ${builder}.")
endif()

# Use relative names and file contents, so identical checkouts can share a
# build. Include uncommitted edits, and ignore unrelated changes in the app.
file(GLOB_RECURSE inputs RELATIVE "${root}"
    "${sfm}/include/*" "${sfm}/src/*" ${bridge}
    "${sfm}/ports/${SFM_PLATFORM}/*" "${sfm}/triplets/*${SFM_PLATFORM}*.cmake"
    "${colmap}/cmake/*" "${colmap}/src/*")
# COLMAP writes this file into the source tree at configure time. Its
# version.cc.in template and the generating CMake script are both inputs.
list(REMOVE_ITEM inputs "external/colmap/src/colmap/util/version.cc")
if(with_flashsfm)
    if(NOT EXISTS "${flashsfm}/CMakeLists.txt")
        message(FATAL_ERROR "Run git submodule update --init external/flashsfm-vulkan")
    endif()
    file(GLOB_RECURSE flash_inputs RELATIVE "${root}"
        "${flashsfm}/src/*" "${flashsfm}/include/*" "${flashsfm}/shaders/*")
    list(APPEND inputs "external/flashsfm-vulkan/CMakeLists.txt" ${flash_inputs})
endif()
list(APPEND inputs "${builder}" "scripts/sfm_artifact.cmake"
    "libs/cross3dgs_sfm/CMakeLists.txt" "libs/cross3dgs_sfm/vcpkg.json"
    "libs/cross3dgs_sfm/vcpkg-configuration.json" "external/colmap/CMakeLists.txt")
set(contents "")
foreach(input IN LISTS inputs)
    # Hash text independently of the checkout's CRLF/LF convention.
    file(READ "${root}/${input}" source)
    string(REPLACE "\r\n" "\n" source "${source}")
    string(SHA256 sha "${source}")
    string(APPEND contents "${input} ${sha}\n")
endforeach()
string(SHA256 source_hash "${contents}")
file(SHA256 "${SFM_LIBRARY}" library_hash)
set(expected "${source_hash}\n${library_hash}\nflashsfm=${with_flashsfm}\n")
if(SFM_RECORD)
    file(WRITE "${receipt}" "${expected}")
else()
    file(READ "${receipt}" actual)
    if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "Stale or mismatched SfM library: ${SFM_LIBRARY}. Rebuild with ${builder}.")
    endif()
endif()
