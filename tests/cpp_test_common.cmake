function(run expected)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE output
                  ERROR_VARIABLE error TIMEOUT 90)
  if(NOT "${rc}" STREQUAL "${expected}")
    message(FATAL_ERROR "${ARGN} returned ${rc}\n${output}\n${error}")
  endif()
  set(log "${output}${error}" PARENT_SCOPE)
endfunction()

set(src "${CMAKE_CURRENT_LIST_DIR}")
