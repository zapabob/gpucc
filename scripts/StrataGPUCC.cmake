# Opt-in via CMAKE_PROJECT_strata_INCLUDE or CMAKE_PROJECT_strata_hy4_INCLUDE.
# Retain Strata's existing library target, link interface and host toolchain.
include_guard(GLOBAL)
function(gpucc_strata_zstd)
  if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
     NOT CMAKE_GENERATOR STREQUAL "Ninja" OR NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR "Strata GPUCC requires Windows x64, MSVC, Ninja and Release")
  endif()
  if(NOT IS_ABSOLUTE "${GPUCC_EXECUTABLE}" OR NOT EXISTS "${GPUCC_EXECUTABLE}")
    message(FATAL_ERROR "Set GPUCC_EXECUTABLE to the absolute path of gpucc.exe")
  endif()
  if(NOT TARGET strata_zstd_dec)
    message(FATAL_ERROR "Expected Strata's bundled strata_zstd_dec target")
  endif()
  get_target_property(files strata_zstd_dec SOURCES)
  get_target_property(defs strata_zstd_dec COMPILE_DEFINITIONS)
  get_target_property(opts strata_zstd_dec COMPILE_OPTIONS)
  # The unified engine adds C++/CUDA-only options in its parent directory.
  if(opts)
    list(FILTER opts EXCLUDE REGEX "^[$]<[$]<COMPILE_LANGUAGE:(CXX|CUDA)>:[^<>]+>$")
  endif()
  if(NOT defs STREQUAL "ZSTD_DISABLE_ASM=1" OR opts)
    message(FATAL_ERROR "Unexpected strata_zstd_dec compiler settings: ${defs} ${opts}")
  endif()
  set(expected common/debug.c common/entropy_common.c common/error_private.c
      common/fse_decompress.c common/xxhash.c common/zstd_common.c
      decompress/huf_decompress.c decompress/zstd_ddict.c
      decompress/zstd_decompress.c decompress/zstd_decompress_block.c)
  list(GET files 0 first)
  get_filename_component(dir "${first}" DIRECTORY)
  get_filename_component(zstd "${dir}" DIRECTORY)
  if(NOT zstd MATCHES "/third_party/zstd-dec$")
    message(FATAL_ERROR "Expected the bundled zstd-dec source tree")
  endif()
  get_filename_component(bin "${GPUCC_EXECUTABLE}" DIRECTORY)
  get_filename_component(inc "${bin}/../include" ABSOLUTE)
  if(NOT EXISTS "${inc}/win64/stdlib.h")
    message(FATAL_ERROR "Missing gpucc headers under ${inc}")
  endif()
  file(GLOB_RECURSE headers CONFIGURE_DEPENDS "${zstd}/*.h" "${inc}/*.h")
  set(objects)
  foreach(src IN LISTS files)
    file(RELATIVE_PATH rel "${zstd}" "${src}")
    if(NOT rel IN_LIST expected)
      message(FATAL_ERROR "Unreviewed decoder input ${src}")
    endif()
    list(REMOVE_ITEM expected "${rel}")
    get_filename_component(name "${src}" NAME_WE)
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/gpucc-zstd/${name}.obj")
    add_custom_command(OUTPUT "${obj}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/gpucc-zstd"
      COMMAND "${CMAKE_COMMAND}" -E env "GPUCC_INCLUDE_DIR=${inc}"
        "${GPUCC_EXECUTABLE}" --target=win64 -DNDEBUG -DZSTD_DISABLE_ASM=1
        "-I${zstd}" "-I${zstd}/common" "-I${zstd}/decompress" -c "${src}" -o "${obj}"
      DEPENDS "${GPUCC_EXECUTABLE}" "${src}" ${headers}
      COMMENT "gpucc Win64: ${rel}" JOB_POOL gpucc_strata VERBATIM)
    list(APPEND objects "${obj}")
  endforeach()
  if(expected)
    message(FATAL_ERROR "Missing decoder sources: ${expected}")
  endif()
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS gpucc_strata=1)
  set_source_files_properties(${objects} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
  set_target_properties(strata_zstd_dec PROPERTIES LINKER_LANGUAGE C SOURCES "${objects}")
  get_filename_component(engine "${zstd}/../.." ABSOLUTE)
  if(EXISTS "${engine}/src/artifact/strata_reader.cpp")
    add_executable(gpucc_strata_reader_check EXCLUDE_FROM_ALL
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_reader_check.cpp"
      "${engine}/src/artifact/strata_reader.cpp")
    target_compile_features(gpucc_strata_reader_check PRIVATE cxx_std_20)
    target_include_directories(gpucc_strata_reader_check PRIVATE "${engine}/include")
    target_link_libraries(gpucc_strata_reader_check PRIVATE strata_zstd_dec)
    add_custom_target(gpucc_strata_check
      COMMAND "$<TARGET_FILE:gpucc_strata_reader_check>"
      WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/gpucc-zstd"
      DEPENDS gpucc_strata_reader_check VERBATIM)
  endif()
  message(STATUS "gpucc: building Strata's bundled Zstd decoder on the GPU")
endfunction()
cmake_language(DEFER CALL gpucc_strata_zstd)
