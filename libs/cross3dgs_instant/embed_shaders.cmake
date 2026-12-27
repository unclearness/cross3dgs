# Split literals at line boundaries for MSVC's single-literal size limit.
file(GLOB sources RELATIVE "${CMAKE_CURRENT_LIST_DIR}/shaders"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/*.comp"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/*.glsl")
set(code "#include <string_view>\nnamespace cross3dgs::instant::detail {\nstd::string_view EmbeddedShader(std::string_view name) {\n")
foreach(name IN LISTS sources)
    file(READ "${CMAKE_CURRENT_LIST_DIR}/shaders/${name}" source)
    string(REPLACE "\\" "\\\\" source "${source}")
    string(REPLACE "\"" "\\\"" source "${source}")
    string(REPLACE "\n" "\\n\"\n        \"" source "${source}")
    string(APPEND code "    if (name == \"${name}\") return\n        \"${source}\";\n")
endforeach()
string(APPEND code "    return {};\n}\n}\n")
file(WRITE "${OUTPUT}" "${code}")
