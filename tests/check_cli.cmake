foreach(arguments IN ITEMS "--iterations;0" "--iterations;-1" "--threads;0"
        "--quant-scale;invalid" "--quant-scale;nan" "--zero-point;invalid")
    execute_process(COMMAND "${APP}" ${arguments}
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    if(status EQUAL 0 OR NOT errors MATCHES "invalid or missing command-line argument")
        message(FATAL_ERROR "Invalid arguments '${arguments}' were not rejected: ${status}\n${output}\n${errors}")
    endif()
endforeach()

execute_process(COMMAND "${APP}" --help
    RESULT_VARIABLE status OUTPUT_VARIABLE output)
if(NOT status EQUAL 0 OR NOT output MATCHES "Usage:")
    message(FATAL_ERROR "Help failed: ${status}\n${output}")
endif()
