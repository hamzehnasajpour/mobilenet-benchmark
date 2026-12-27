add_executable(edge-ai-benchmark-tests
    test_statistics.cpp
)

target_link_libraries(edge-ai-benchmark-tests PRIVATE edge_ai_benchmark)

add_test(NAME edge-ai-benchmark-tests COMMAND edge-ai-benchmark-tests)

add_executable(ssd-postprocessor-tests test_ssd_postprocessor.cpp)
target_link_libraries(ssd-postprocessor-tests PRIVATE edge_ai_benchmark)
add_test(NAME ssd-postprocessor-tests COMMAND ssd-postprocessor-tests)

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/hash-fixture.txt" "abc")
add_executable(hash-tests test_hash.cpp)
target_link_libraries(hash-tests PRIVATE edge_ai_benchmark)
add_test(NAME hash-tests COMMAND hash-tests "${CMAKE_CURRENT_BINARY_DIR}/hash-fixture.txt")

if(OpenCV_FOUND)
    add_executable(benchmark-pipeline-tests test_benchmark.cpp)
    target_link_libraries(benchmark-pipeline-tests PRIVATE edge_ai_benchmark)
    add_test(NAME benchmark-pipeline-tests COMMAND benchmark-pipeline-tests "${CMAKE_CURRENT_BINARY_DIR}/pipeline-test.bmp")
endif()

add_test(NAME cli-validation
    COMMAND ${CMAKE_COMMAND}
        "-DAPP=$<TARGET_FILE:edge-ai-benchmark>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/check_cli.cmake")

add_test(NAME dependency-check
    COMMAND ${CMAKE_COMMAND}
        "-DAPP=$<TARGET_FILE:edge-ai-benchmark>"
        "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/dependency-check-fixtures"
        "-DOPENCV_ENABLED=${OpenCV_FOUND}"
        "-DONNX_ENABLED=${onnxruntime_FOUND}"
        "-DOPENSSL_ENABLED=${OpenSSL_FOUND}"
        "-DSTAI_ENABLED=${STAI_MPU_AVAILABLE}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/check_dependencies.cmake")
