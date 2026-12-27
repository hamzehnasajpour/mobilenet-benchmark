file(MAKE_DIRECTORY "${TEST_DIR}/images" "${TEST_DIR}/empty")
file(WRITE "${TEST_DIR}/model.onnx" "test")
file(WRITE "${TEST_DIR}/images/image.jpg" "test")

function(require_text text expected)
    string(FIND "${text}" "${expected}" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "Expected '${expected}' in:\n${text}")
    endif()
endfunction()

execute_process(
    COMMAND "${APP}" --check-dependencies
        --model "${TEST_DIR}/model.onnx" --dataset "${TEST_DIR}/images"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(OPENCV_ENABLED AND ONNX_ENABLED)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "Expected success: ${status}\n${output}\n${errors}")
    endif()
else()
    if(status EQUAL 0)
        message(FATAL_ERROR "Missing build dependencies were not reported:\n${output}")
    endif()
endif()
if(OPENCV_ENABLED)
    require_text("${output}" "[OK] OpenCV image support")
else()
    require_text("${output}" "[MISSING] OpenCV image support")
endif()
if(ONNX_ENABLED)
    require_text("${output}" "[OK] ONNX Runtime CPU backend")
else()
    require_text("${output}" "[MISSING] ONNX Runtime CPU backend")
endif()
require_text("${output}" "[OK] Model file is readable")
require_text("${output}" "[OK] Dataset: 1 file(s) with supported image extensions")
if(OPENSSL_ENABLED)
    require_text("${output}" "[OK] OpenSSL SHA-256 support")
else()
    require_text("${output}" "[OPTIONAL] OpenSSL SHA-256 support")
endif()

execute_process(
    COMMAND "${APP}" --check-dependencies
        --model "${TEST_DIR}/missing.onnx" --dataset "${TEST_DIR}/empty"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(status EQUAL 0)
    message(FATAL_ERROR "Missing inputs were not reported:\n${output}")
endif()
require_text("${output}" "[MISSING] Model file")
require_text("${output}" "[MISSING] Dataset")

execute_process(
    COMMAND "${APP}" --check-dependencies --dataset "${TEST_DIR}/missing-directory"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(status EQUAL 0)
    message(FATAL_ERROR "Unspecified model and missing dataset were not reported:\n${output}")
endif()
require_text("${output}" "[MISSING] Model: supply a model file")
require_text("${output}" "[MISSING] Dataset")

execute_process(
    COMMAND "${APP}" --check-dependencies --backend stai-npu
        --model "${TEST_DIR}/model.onnx" --dataset "${TEST_DIR}/images"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(STAI_ENABLED)
    require_text("${output}" "[OK] STAI MPU backend")
else()
    if(status EQUAL 0)
        message(FATAL_ERROR "Unavailable STAI backend was not reported:\n${output}")
    endif()
    require_text("${output}" "[MISSING] STAI MPU/NPU backend")
endif()
