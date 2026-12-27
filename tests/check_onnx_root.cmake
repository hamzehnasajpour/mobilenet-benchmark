set(arguments
    -S "${PROJECT_ROOT}" -B "${TEST_BUILD}" -G "${GENERATOR}"
    "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}"
    -DCMAKE_DISABLE_FIND_PACKAGE_OpenCV=ON
    -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON
    -DBUILD_TESTING=OFF)

execute_process(
    COMMAND "${CMAKE_COMMAND}" ${arguments} "-DONNXRUNTIME_ROOT=${RUNTIME_ROOT}"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Valid ONNX Runtime root failed:\n${output}\n${errors}")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" ${arguments} "-DONNXRUNTIME_ROOT=${TEST_BUILD}/missing-runtime"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(status EQUAL 0)
    message(FATAL_ERROR "Invalid ONNX Runtime root was accepted:\n${output}")
endif()
string(FIND "${output}${errors}" "ONNX Runtime headers or library not found" position)
if(position EQUAL -1)
    message(FATAL_ERROR "Expected missing runtime diagnostic:\n${output}\n${errors}")
endif()
