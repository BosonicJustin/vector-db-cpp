# vdb-gui — Dear ImGui + GLFW + OpenGL3 graphical UI.
#
# Dear ImGui is vendored under third_party/imgui (source compiled directly into
# this target). GLFW and OpenGL are found via CMake; on macOS the OpenGL
# framework resolves the raw glViewport/glClear calls made in main.cpp.

find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)

set(IMGUI_DIR ${CMAKE_SOURCE_DIR}/third_party/imgui)

add_executable(vdb-gui
  main.cpp
  ${IMGUI_DIR}/imgui.cpp
  ${IMGUI_DIR}/imgui_draw.cpp
  ${IMGUI_DIR}/imgui_tables.cpp
  ${IMGUI_DIR}/imgui_widgets.cpp
  ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
  ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(vdb-gui PRIVATE
  ${IMGUI_DIR}
  ${IMGUI_DIR}/backends
)

target_link_libraries(vdb-gui PRIVATE vdb glfw)

if(APPLE)
  # Link the OpenGL framework directly (plus GLFW's Cocoa/IOKit/CoreVideo deps).
  target_link_libraries(vdb-gui PRIVATE
    "-framework OpenGL"
    "-framework Cocoa"
    "-framework IOKit"
    "-framework CoreVideo"
  )
else()
  target_link_libraries(vdb-gui PRIVATE ${OPENGL_LIBRARIES})
endif()

# macOS marks legacy OpenGL calls deprecated; they still work, so silence it.
target_compile_definitions(vdb-gui PRIVATE GL_SILENCE_DEPRECATION)

if(NOT MSVC)
  target_compile_options(vdb-gui PRIVATE -O2)
endif()