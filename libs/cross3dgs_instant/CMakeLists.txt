# Ship the same GLSL in desktop and mobile binaries. Generate at build
# time so a newly included file also reaches an existing Xcode project.
file(GLOB _instant_shaders CONFIGURE_DEPENDS shaders/*.comp shaders/*.glsl)
set(_embedded "${CMAKE_CURRENT_BINARY_DIR}/embedded_shaders.cpp")
add_custom_command(OUTPUT "${_embedded}"
    COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${_embedded}" -P
            "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.cmake"
    DEPENDS embed_shaders.cmake ${_instant_shaders}
    VERBATIM)

add_library(cross3dgs_instant STATIC
    "${_embedded}"
    src/model.cpp
    src/run.cpp
    src/schedule.cpp
    src/scene.cpp
    src/structure_tensor.cpp
    src/trainer.cpp)
target_include_directories(cross3dgs_instant PUBLIC include)
target_link_libraries(cross3dgs_instant PUBLIC cross3dgs_gpu cross3dgs glm::glm
                      PRIVATE cross3dgs_stb)
if(MSVC)
    target_compile_options(cross3dgs_instant PRIVATE /W4 /permissive- /utf-8)
endif()
