# Performance drivers are not registered as correctness cases.

find_package(Threads REQUIRED)

# The drivers link the same production archives as an actual search. SPTAGLibStatic and the GPU
# QueryCache archive SPTAGGpuPosting reference each other, so the link group rescans both until
# every symbol resolves. Boost_LIBRARIES comes from the Boost lookup in the top-level
# CMakeLists.txt.
function(rvector_link_production target)
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/AnnService)
    target_link_libraries(${target} PRIVATE
        "$<LINK_GROUP:RESCAN,SPTAGLibStatic,SPTAGGpuPosting>"
        Threads::Threads ${Boost_LIBRARIES})
endfunction()

# Search driver for similarity-skew sets: the query stream of one set, an optional cache prefill
# stage and the stream recall; UInt8 (SIFT), Int8 (SPACEV) and Float (float32 sets).
add_executable(SkewSearchWorkload SkewSearchWorkload.cpp)
rvector_link_production(SkewSearchWorkload)
add_executable(SkewSearchWorkloadInt8 SkewSearchWorkload.cpp)
rvector_link_production(SkewSearchWorkloadInt8)
target_compile_definitions(SkewSearchWorkloadInt8 PRIVATE RVECTOR_BENCH_VALUE_TYPE=std::int8_t)
add_executable(SkewSearchWorkloadFloat SkewSearchWorkload.cpp)
rvector_link_production(SkewSearchWorkloadFloat)
target_compile_definitions(SkewSearchWorkloadFloat PRIVATE RVECTOR_BENCH_VALUE_TYPE=float)

# With RVECTOR_KC the drivers register the kcnet posting source
# (KcDataMode=grpc), report the kcnet read counters and accept --stream-results-out. Without it
# they are compiled exactly as above.
if (RVECTOR_KC)
    foreach(driver SkewSearchWorkload SkewSearchWorkloadInt8 SkewSearchWorkloadFloat)
        target_compile_definitions(${driver} PRIVATE RVECTOR_KC)
        target_link_libraries(${driver} PRIVATE SPTAGKc)
    endforeach()
endif()
