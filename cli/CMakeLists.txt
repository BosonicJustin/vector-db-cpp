add_executable(vdb-cli main.cpp)
target_link_libraries(vdb-cli PRIVATE vdb)

if(NOT MSVC)
  target_compile_options(vdb-cli PRIVATE -O2)
endif()