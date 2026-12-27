add_executable(cross_3dgs_tests cpu/test_dataset.cpp)
target_link_libraries(cross_3dgs_tests PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_tests PRIVATE /W4 /permissive- /utf-8)
endif()
set(CROSS3DGS_BICYCLE_TEST_ROOT "${CMAKE_SOURCE_DIR}/data/360_v2/bicycle")
if(EXISTS "${CROSS3DGS_BICYCLE_TEST_ROOT}")
    add_test(NAME Cross3dgs.DatasetBicycle
        COMMAND cross_3dgs_tests "${CROSS3DGS_BICYCLE_TEST_ROOT}")
else()
    message(STATUS
        "Mip-NeRF 360 bicycle is absent; skipping dataset-dependent CTest")
endif()

add_executable(cross_3dgs_forward_test gpu/test_gaussian_forward.cpp)
target_link_libraries(cross_3dgs_forward_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_forward_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.GaussianForward COMMAND cross_3dgs_forward_test)

# Validation/profiling probe. Kept out of CTest because it performs
# repeated timestamped GPU runs and writes structured artifacts on request.
add_executable(cross_3dgs_atomic_free_probe gpu/atomic_free_probe.cpp)
target_link_libraries(cross_3dgs_atomic_free_probe PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_atomic_free_probe PRIVATE /W4 /permissive- /utf-8)
endif()

add_executable(cross_3dgs_cpu_oracle_test gpu/test_cpu_oracle.cpp)
target_link_libraries(cross_3dgs_cpu_oracle_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_cpu_oracle_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.CpuDoubleOracle COMMAND cross_3dgs_cpu_oracle_test)

add_executable(cross_3dgs_chunked_backward_test gpu/test_chunked_backward.cpp)
target_link_libraries(cross_3dgs_chunked_backward_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_chunked_backward_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.ChunkedRasterBackward COMMAND cross_3dgs_chunked_backward_test)

add_executable(cross_3dgs_exact_tile_cull_test gpu/test_exact_tile_cull.cpp)
target_link_libraries(cross_3dgs_exact_tile_cull_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_exact_tile_cull_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.ExactTileCull COMMAND cross_3dgs_exact_tile_cull_test)

add_executable(cross_3dgs_schedule_ledger_test
    cpu/test_schedule_ledger.cpp)
target_link_libraries(cross_3dgs_schedule_ledger_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_schedule_ledger_test
        PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.ScheduleLedger
    COMMAND cross_3dgs_schedule_ledger_test)

# The capture-to-view apps' MP4/MOV metadata reader: the one part of
# libs/cross3dgs_sfm that does not need COLMAP.
add_executable(cross_3dgs_video_metadata_test cpu/test_video_metadata.cpp
    "${CMAKE_SOURCE_DIR}/libs/cross3dgs_sfm/src/video_metadata.cc")
target_include_directories(cross_3dgs_video_metadata_test PRIVATE
    "${CMAKE_SOURCE_DIR}/libs/cross3dgs_sfm/include")
target_compile_features(cross_3dgs_video_metadata_test PRIVATE cxx_std_17)
if(MSVC)
    target_compile_options(cross_3dgs_video_metadata_test
        PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.VideoMetadata COMMAND cross_3dgs_video_metadata_test)

add_executable(cross_3dgs_orbit_view_test cpu/test_orbit_view.cpp)
target_link_libraries(cross_3dgs_orbit_view_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_orbit_view_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.OrbitView COMMAND cross_3dgs_orbit_view_test)

add_executable(cross_3dgs_ply_export_test cpu/test_ply_export.cpp)
target_link_libraries(cross_3dgs_ply_export_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_ply_export_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.PlyExport COMMAND cross_3dgs_ply_export_test)

add_executable(cross_3dgs_training_preview_test cpu/test_training_preview.cpp)
target_link_libraries(cross_3dgs_training_preview_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_training_preview_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.TrainingPreview COMMAND cross_3dgs_training_preview_test)

add_executable(cross_3dgs_radix_test gpu/test_radix_sort.cpp)
target_link_libraries(cross_3dgs_radix_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_radix_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.RadixSort COMMAND cross_3dgs_radix_test)

add_executable(cross_3dgs_instant_test gpu/test_instant_kernels.cpp)
add_executable(cross_3dgs_instant_schedule_test cpu/test_instant_schedule.cpp)
add_executable(cross_3dgs_instant_io_test cpu/test_instant_io.cpp)
add_executable(cross_3dgs_instant_mobile_test
    gpu/test_instant_mobile.cpp
    ../ios/e2e/app/E2eEngine.cpp
    ../android/app/src/main/cpp/device_caps.cpp)
target_compile_definitions(cross_3dgs_instant_mobile_test PRIVATE CROSS_3DGS_WITH_INSTANTGS=1)
target_include_directories(cross_3dgs_instant_mobile_test PRIVATE ../ios/e2e/app)
target_link_libraries(cross_3dgs_instant_mobile_test PRIVATE spdlog::spdlog)
foreach(_target IN ITEMS cross_3dgs_instant_test cross_3dgs_instant_schedule_test
                         cross_3dgs_instant_io_test cross_3dgs_instant_mobile_test)
    target_include_directories(${_target} PRIVATE ../libs/cross3dgs_instant/src)
    target_link_libraries(${_target} PRIVATE cross3dgs_instant)
    if(MSVC)
        target_compile_options(${_target} PRIVATE /W4 /permissive- /utf-8)
    endif()
endforeach()
add_test(NAME Cross3dgs.InstantKernels COMMAND cross_3dgs_instant_test
    "${CMAKE_SOURCE_DIR}/libs/cross3dgs_instant/shaders")
set_tests_properties(Cross3dgs.InstantKernels PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME Cross3dgs.InstantSchedule COMMAND cross_3dgs_instant_schedule_test)
add_test(NAME Cross3dgs.InstantIO COMMAND cross_3dgs_instant_io_test)
add_test(NAME Cross3dgs.InstantMobile COMMAND cross_3dgs_instant_mobile_test)
set_tests_properties(Cross3dgs.InstantMobile PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    add_executable(cross_3dgs_ios_replay_test
        cpu/test_ios_replay.mm
        ../ios/e2e/app/E2eProject.mm
        ../ios/e2e/app/E2ePipeline.cpp)
    set_target_properties(cross_3dgs_ios_replay_test PROPERTIES OBJCXX_STANDARD 20)
    target_compile_options(cross_3dgs_ios_replay_test PRIVATE "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
    target_include_directories(cross_3dgs_ios_replay_test PRIVATE ../ios/e2e/app)
    target_link_libraries(cross_3dgs_ios_replay_test PRIVATE "-framework Foundation")
    add_test(NAME Cross3dgs.IOSReplay COMMAND cross_3dgs_ios_replay_test)
endif()

add_executable(cross_3dgs_buffer_zero_init_test gpu/test_buffer_zero_init.cpp)
target_link_libraries(cross_3dgs_buffer_zero_init_test PRIVATE cross3dgs)
if(MSVC)
    target_compile_options(cross_3dgs_buffer_zero_init_test PRIVATE /W4 /permissive- /utf-8)
endif()
add_test(NAME Cross3dgs.BufferZeroInit COMMAND cross_3dgs_buffer_zero_init_test)
