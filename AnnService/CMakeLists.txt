# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

set(AnnService ${PROJECT_SOURCE_DIR}/AnnService)

include_directories(${AnnService})

file(GLOB_RECURSE HDR_FILES ${AnnService}/inc/Core/*.h  ${AnnService}/inc/Helper/*.h)
file(GLOB_RECURSE SRC_FILES ${AnnService}/src/Core/*.cpp ${AnnService}/src/Helper/*.cpp)

list(REMOVE_ITEM HDR_FILES
    ${AnnService}/inc/Core/Common/DistanceUtils.h
    ${AnnService}/inc/Core/Common/SIMDUtils.h 
    ${AnnService}/inc/Core/Common/InstructionUtils.h
    ${AnnService}/inc/Core/Common/CommonUtils.h
    )

list(REMOVE_ITEM SRC_FILES
    ${AnnService}/src/Core/Common/DistanceUtils.cpp
    ${AnnService}/src/Core/Common/SIMDUtils.cpp
    ${AnnService}/src/Core/Common/InstructionUtils.cpp
    )

add_library (DistanceUtils STATIC 
    inc/Core/Common/DistanceUtils.h
    inc/Core/Common/SIMDUtils.h
    inc/Core/Common/InstructionUtils.h
    inc/Core/Common/CommonUtils.h
    src/Core/Common/DistanceUtils.cpp
    src/Core/Common/SIMDUtils.cpp
    src/Core/Common/InstructionUtils.cpp
    )

if(${CMAKE_CXX_COMPILER_ID} STREQUAL "GNU")
    target_compile_options(DistanceUtils PRIVATE -mavx2 -mavx -msse -msse2 -mavx512f -mavx512bw -mavx512dq -fPIC)
    # Sum variants currently use SSE2 intrinsics, including the AVX-labelled
    # entry points. Keep global AVX-512 flags from emitting EVEX instructions
    # inside the sum selected on an AVX2-only CPU (delta posting decode).
    set_source_files_properties(src/Core/Common/SIMDUtils.cpp PROPERTIES
        COMPILE_OPTIONS "-mno-avx512f;-mno-avx512bw;-mno-avx512dq;-mno-avx2;-mno-avx")
endif()

add_library (SPTAGLibStatic STATIC ${SRC_FILES} ${HDR_FILES})
target_link_libraries (SPTAGLibStatic DistanceUtils ${NUMA_LIBRARY_STATIC} ${TBB_LIBRARIES})

if(${CMAKE_CXX_COMPILER_ID} STREQUAL "GNU")
    target_compile_options(SPTAGLibStatic PRIVATE -fPIC)
endif()

install(TARGETS SPTAGLibStatic
  RUNTIME DESTINATION bin
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib)

if (NOT LIBRARYONLY)
    # quantizer is SPTAG's PQ training/encoding tool.
    file(GLOB QUANTIZER_HDR_FILES ${AnnService}/inc/Quantizer/*.h)
    file(GLOB QUANTIZER_FILES ${AnnService}/src/Quantizer/*.cpp)
    add_executable (quantizer ${QUANTIZER_FILES} ${QUANTIZER_HDR_FILES})
    target_link_libraries(quantizer ${Boost_LIBRARIES} SPTAGLibStatic)

    # PQ side files of a FILEIO SPANN index: codebook, VID-ordered codes and the posting member
    # lists, built beside an unchanged index.
    file(GLOB PQSIDEBUILDER_FILES ${AnnService}/src/PqSideBuilder/*.cpp)
    add_executable (pqsidebuilder ${PQSIDEBUILDER_FILES} ${QUANTIZER_HDR_FILES})
    target_link_libraries(pqsidebuilder ${Boost_LIBRARIES} SPTAGLibStatic)

    install(TARGETS quantizer pqsidebuilder
      RUNTIME DESTINATION bin
      ARCHIVE DESTINATION lib
      LIBRARY DESTINATION lib)
endif()

# ssdserving builds a SPANN index (and can search it) from an ini file.
file(GLOB_RECURSE SSD_SERVING_HDR_FILES ${AnnService}/inc/SSDServing/*.h)
file(GLOB_RECURSE SSD_SERVING_FILES ${AnnService}/src/SSDServing/*.cpp)

add_executable(ssdserving ${SSD_SERVING_HDR_FILES} ${SSD_SERVING_FILES})
target_link_libraries(ssdserving SPTAGLibStatic ${Boost_LIBRARIES} ${TBB_LIBRARIES})
target_compile_definitions(ssdserving PRIVATE _exe)

install(TARGETS ssdserving
  RUNTIME DESTINATION bin
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib)

# CUDA kernels of the QueryCache runtime; they need only the CUDA runtime and cuBLAS (no RAFT).
if (GPU_ROUTING)
    add_library(SPTAGGpuPosting STATIC
        src/Core/RVector/Gpu/QueryCacheResident.cu
        src/Core/RVector/Gpu/QueryCacheResidentEpoch.cu
        src/Core/RVector/Gpu/PostingArena.cu
        src/Core/RVector/HeadMatrix/HeadMatrixRouter.cu
        src/Core/RVector/Gpu/PqArena.cu
        src/Core/RVector/Gpu/GpuDeviceMemory.cu)
    set_target_properties(SPTAGGpuPosting PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(SPTAGGpuPosting PRIVATE ${AnnService})
    target_compile_options(SPTAGGpuPosting PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--expt-relaxed-constexpr>)
    target_link_libraries(SPTAGGpuPosting PUBLIC CUDA::cudart CUDA::cublas)
    install(TARGETS SPTAGGpuPosting ARCHIVE DESTINATION lib)
    # The host side of the QueryCache in SPTAGLibStatic calls these kernels.
    target_link_libraries(SPTAGLibStatic SPTAGGpuPosting)
endif()

# The kcnet adapters live in src/Kc and inc/Kc, outside the
# GLOB_RECURSE'd src/Core and src/Helper above, so they are compiled only with RVECTOR_KC.
#   SPTAGKc  the kcnet posting source (KcDataMode=grpc) that a program registers before it loads
#            an index (links libkcclient.so)
if (RVECTOR_KC)
    add_library(SPTAGKc STATIC
        inc/Kc/KcPostingSource.h
        src/Kc/KcPostingSource.cpp)
    target_include_directories(SPTAGKc PUBLIC ${AnnService} ${KCNET_INCLUDE_DIR})
    target_compile_options(SPTAGKc PRIVATE -fPIC)
    target_link_libraries(SPTAGKc PUBLIC ${KCNET_CLIENT_LIBRARY})
endif()
