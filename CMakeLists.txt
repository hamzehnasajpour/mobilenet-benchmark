cmake_minimum_required(VERSION 3.16)
project(edge-ai-benchmark VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build unit tests" ON)

find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Root of an ONNX Runtime development package")
if(ONNXRUNTIME_ROOT)
    unset(ONNXRUNTIME_INCLUDE_DIR CACHE)
    unset(ONNXRUNTIME_LIBRARY CACHE)
    unset(ONNXRUNTIME_DLL CACHE)
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES include NO_DEFAULT_PATH)
    find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
        HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
    if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
        message(FATAL_ERROR "ONNX Runtime headers or library not found under ${ONNXRUNTIME_ROOT}")
    endif()
    add_library(onnxruntime::onnxruntime SHARED IMPORTED)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
    if(WIN32)
        find_file(ONNXRUNTIME_DLL NAMES onnxruntime.dll
            HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES lib bin NO_DEFAULT_PATH)
        if(NOT ONNXRUNTIME_DLL)
            message(FATAL_ERROR "onnxruntime.dll not found under ${ONNXRUNTIME_ROOT}")
        endif()
        set_target_properties(onnxruntime::onnxruntime PROPERTIES
            IMPORTED_IMPLIB "${ONNXRUNTIME_LIBRARY}" IMPORTED_LOCATION "${ONNXRUNTIME_DLL}")
    else()
        set_target_properties(onnxruntime::onnxruntime PROPERTIES
            IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}")
    endif()
    set(onnxruntime_FOUND TRUE)
else()
    find_package(onnxruntime QUIET)
endif()
find_package(OpenSSL QUIET COMPONENTS Crypto)

set(STAI_MPU_ROOT "" CACHE PATH "Root containing STAI MPU development headers")
if(UNIX AND NOT APPLE)
    unset(STAI_MPU_INCLUDE_DIR CACHE)
    unset(STAI_MPU_LIBRARY CACHE)
    if(STAI_MPU_ROOT)
        find_path(STAI_MPU_INCLUDE_DIR stai_mpu_network.h
            HINTS "${STAI_MPU_ROOT}" PATH_SUFFIXES include include/stai_mpu stai_mpu
            NO_DEFAULT_PATH)
        if(NOT STAI_MPU_INCLUDE_DIR)
            message(FATAL_ERROR "STAI MPU headers not found under ${STAI_MPU_ROOT}")
        endif()
    else()
        find_path(STAI_MPU_INCLUDE_DIR stai_mpu_network.h PATH_SUFFIXES stai_mpu)
    endif()
    find_library(STAI_MPU_LIBRARY NAMES stai_mpu)
    if(NOT STAI_MPU_LIBRARY)
        find_file(STAI_MPU_LIBRARY NAMES libstai_mpu.so.6 PATHS /usr/lib /usr/local/lib)
    endif()
endif()

add_library(edge_ai_benchmark STATIC
    src/benchmark/BenchmarkEngine.cpp
    src/benchmark/ModelValidation.cpp
    src/benchmark/SsdPostprocessor.cpp
    src/image/ImageLoader.cpp
    src/image/Preprocessor.cpp
    src/inference/IInferenceBackend.cpp
    src/inference/onnx/OnnxRuntimeBackend.cpp
    src/inference/stai/StaiMpuBackend.cpp
    src/logging/Logger.cpp
    src/system/SystemInfo.cpp
    src/results/ResultsExporter.cpp
)

target_include_directories(edge_ai_benchmark
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(edge_ai_benchmark PUBLIC cxx_std_17)

if(WIN32)
    target_link_libraries(edge_ai_benchmark PUBLIC psapi bcrypt)
endif()

if(OpenCV_FOUND)
    target_link_libraries(edge_ai_benchmark PUBLIC opencv_core opencv_imgproc opencv_imgcodecs)
    target_compile_definitions(edge_ai_benchmark PUBLIC EDGE_AI_HAS_OPENCV)
    message(STATUS "OpenCV image support enabled")
else()
    message(STATUS "OpenCV not found; image loading unavailable")
endif()

if(onnxruntime_FOUND)
    target_link_libraries(edge_ai_benchmark PUBLIC onnxruntime::onnxruntime)
    target_compile_definitions(edge_ai_benchmark PUBLIC EDGE_AI_HAS_ONNX_RUNTIME)
    message(STATUS "ONNX Runtime CPU backend enabled")
else()
    message(STATUS "ONNX Runtime not found; CPU backend unavailable")
endif()

if(OpenSSL_FOUND)
    target_link_libraries(edge_ai_benchmark PUBLIC OpenSSL::Crypto)
    target_compile_definitions(edge_ai_benchmark PUBLIC EDGE_AI_HAS_OPENSSL)
endif()

set(STAI_MPU_AVAILABLE OFF)
if(STAI_MPU_INCLUDE_DIR AND STAI_MPU_LIBRARY)
    set(STAI_MPU_AVAILABLE ON)
    target_include_directories(edge_ai_benchmark PRIVATE "${STAI_MPU_INCLUDE_DIR}")
    target_link_libraries(edge_ai_benchmark PUBLIC "${STAI_MPU_LIBRARY}")
    target_compile_definitions(edge_ai_benchmark PUBLIC EDGE_AI_HAS_STAI_MPU)
    message(STATUS "STAI MPU backend enabled")
else()
    message(STATUS "STAI MPU development files not found; NPU backend unavailable")
endif()

add_executable(edge-ai-benchmark src/main.cpp)
target_link_libraries(edge-ai-benchmark PRIVATE edge_ai_benchmark)

if(WIN32 AND onnxruntime_FOUND)
    add_custom_command(TARGET edge-ai-benchmark POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:onnxruntime::onnxruntime>
            $<TARGET_FILE_DIR:edge-ai-benchmark>
        VERBATIM)
endif()

enable_testing()
if(BUILD_TESTING)
    add_subdirectory(tests)
    if(onnxruntime_FOUND)
        add_test(NAME onnx-backend-listing COMMAND edge-ai-benchmark --list-backends)
        set_tests_properties(onnx-backend-listing PROPERTIES
            PASS_REGULAR_EXPRESSION "onnx-cpu \\[available\\]")
    endif()
    if(ONNXRUNTIME_ROOT)
        add_test(NAME onnx-root-discovery
            COMMAND ${CMAKE_COMMAND}
                "-DPROJECT_ROOT=${CMAKE_CURRENT_SOURCE_DIR}"
                "-DTEST_BUILD=${CMAKE_CURRENT_BINARY_DIR}/onnx-root-check"
                "-DRUNTIME_ROOT=${ONNXRUNTIME_ROOT}"
                "-DGENERATOR=${CMAKE_GENERATOR}"
                "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_onnx_root.cmake")
    endif()
endif()
