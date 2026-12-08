# KcSearchServer, the serve mode of RVector on the kcnet request
# plane. It loads a FILEIO index exactly like the SkewSearchWorkload drivers, then answers the
# query batches that a load client (kcload) sends through libkcserve.so. One executable per
# element type, named like the drivers (uint8, int8, float32).
#
# rvector_link_production() comes from Test/benchmark/CMakeLists.txt (added before this folder).
foreach(variant "KcSearchServer;std::uint8_t" "KcSearchServerInt8;std::int8_t"
                "KcSearchServerFloat;float")
    list(GET variant 0 target)
    list(GET variant 1 value_type)

    add_executable(${target} KcSearchServer.cpp)
    rvector_link_production(${target})
    target_include_directories(${target} PRIVATE ${KCNET_INCLUDE_DIR})
    target_compile_definitions(${target} PRIVATE RVECTOR_KC RVECTOR_BENCH_VALUE_TYPE=${value_type})
    target_link_libraries(${target} PRIVATE SPTAGKc ${KCNET_SERVE_LIBRARY})
endforeach()

# Check of the remote data plane without the GPU: the same posting block runs read through the
# local native AIO batch and through kcstore (kcnet batch and synchronous read), compared byte by
# byte (a test program; production runs never use it).
add_executable(rvector_kc_read_check KcReadCheck.cpp)
rvector_link_production(rvector_kc_read_check)
target_link_libraries(rvector_kc_read_check PRIVATE SPTAGKc)
