# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

cmake_minimum_required (VERSION 3.12)

project (SPTAGLib)

function(CXX_COMPILER_DUMPVERSION _OUTPUT_VERSION)
  exec_program(${CMAKE_CXX_COMPILER}
    ARGS ${CMAKE_CXX_COMPILER_ARG1} -dumpversion
    OUTPUT_VARIABLE COMPILER_VERSION
  )

  set(${_OUTPUT_VERSION} ${COMPILER_VERSION} PARENT_SCOPE)
endfunction()

CXX_COMPILER_DUMPVERSION(CXX_COMPILER_VERSION)

option(USE_ASAN "Enable AddressSanitizer (ASAN) for memory debugging" OFF)

if(${CMAKE_CXX_COMPILER_ID} STREQUAL "GNU")
    # require at least gcc 5.0
    if (CXX_COMPILER_VERSION VERSION_LESS 5.0)
        message(FATAL_ERROR "GCC version must be at least 5.0!")
    endif()
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wunreachable-code -Wno-reorder -Wno-pessimizing-move -Wno-delete-non-virtual-dtor -Wno-sign-compare -Wno-unknown-pragmas -Wcast-align -lm -lrt -std=c++17 -fopenmp  -fno-omit-frame-pointer")
    set (CMAKE_CXX_FLAGS_RELEASE "-DNDEBUG -O3")
    set (CMAKE_C_FLAGS_RELEASE "-DNDEBUG -O3")
    set (CMAKE_CXX_FLAGS_DEBUG   "-g -DDEBUG")

    if(USE_ASAN)
        message(STATUS "ASAN is enabled")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fno-omit-frame-pointer")
        set(CMAKE_LINKER_FLAGS "${CMAKE_LINKER_FLAGS} -fsanitize=address")
    endif()

    find_path(NUMA_INCLUDE_DIR NAME numa.h
      HINTS $ENV{HOME}/local/include /opt/local/include /usr/local/include /usr/include)
  
    find_library(NUMA_LIBRARY NAME libnuma.so
      HINTS $ENV{HOME}/local/lib64 $ENV{HOME}/local/lib /usr/local/lib64 /usr/local/lib /opt/local/lib64 /opt/local/lib /usr/lib64 /usr/lib)

    find_library(NUMA_LIBRARY_STATIC NAME libnuma.a
      HINTS $ENV{HOME}/local/lib64 $ENV{HOME}/local/lib /usr/local/lib64 /usr/local/lib /opt/local/lib64 /opt/local/lib /usr/lib64 /usr/lib)
  
    if (NUMA_INCLUDE_DIR AND NUMA_LIBRARY AND NUMA_LIBRARY_STATIC)
        set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -lnuma")
        set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -lnuma")

        include_directories (${NUMA_INCLUDE_DIR})
        message (STATUS "Found numa library: inc=${NUMA_INCLUDE_DIR}, lib=${NUMA_LIBRARY}, staticlib=${NUMA_LIBRARY_STATIC}")
        add_definitions(-DNUMA)
    else ()
        set (NUMA_LIBRARY "")
        set (NUMA_LIBRARY_STATIC "")
        message (STATUS "WARNING: Numa library not found.")
        message (STATUS "Try: 'sudo yum install numactl numactl-devel' (or sudo apt-get install libnuma libnuma-dev)")
    endif ()

else ()
    # Only GCC on Linux is supported.
    message(FATAL_ERROR "Unrecognized compiler (use GCC on Linux)!")
endif()

if (NOT CMAKE_BUILD_TYPE)
    set (CMAKE_BUILD_TYPE Release CACHE STRING "Build types: Release Debug" FORCE)
endif()
message (STATUS "Build type: ${CMAKE_BUILD_TYPE}")

if (${CMAKE_SIZEOF_VOID_P} EQUAL "8")
    set (PROJECTNAME_ARCHITECTURE "x64")
else ()
    set (PROJECTNAME_ARCHITECTURE "x86")
endif ()
message (STATUS "Platform type: ${PROJECTNAME_ARCHITECTURE}")

set(Boost_USE_MULTITHREADED ON)

# Libraries and executables go to <source>/<build type>/ (for example Release/).
set (LIBRARY_OUTPUT_PATH "${PROJECT_SOURCE_DIR}/${CMAKE_BUILD_TYPE}/")
set (EXECUTABLE_OUTPUT_PATH "${PROJECT_SOURCE_DIR}/${CMAKE_BUILD_TYPE}/")

# An optional other output directory, so that a second build tree
# (for example build-kc) does not overwrite the binaries of <source>/<build type>/. Empty (the
# default) keeps the two paths above unchanged.
set (RVECTOR_OUTPUT_DIR "" CACHE PATH
     "Output directory of libraries and executables (empty = <source>/<build type>/)")
if (RVECTOR_OUTPUT_DIR)
    set (LIBRARY_OUTPUT_PATH "${RVECTOR_OUTPUT_DIR}/")
    set (EXECUTABLE_OUTPUT_PATH "${RVECTOR_OUTPUT_DIR}/")
endif()

set (CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR})

find_package(OpenMP)
if (OpenMP_FOUND)
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set (CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
    message (STATUS "Found openmp.")
else()
    message (FATAL_ERROR "Could no find openmp!")
endif()

find_package(Boost 1.66 COMPONENTS system thread serialization wserialization regex filesystem)
if (Boost_FOUND)
    include_directories (${Boost_INCLUDE_DIRS})
    link_directories (${Boost_LIBRARY_DIR})
    message (STATUS "Found Boost.")
    message (STATUS "Include Path: ${Boost_INCLUDE_DIRS}")
    message (STATUS "Library Path: ${Boost_LIBRARY_DIRS}")
    message (STATUS "Library: ${Boost_LIBRARIES}")
else()
    message (FATAL_ERROR "Could not find Boost >= 1.67!")
endif()

option(GPU_ROUTING "Build the GPU QueryCache runtime (CUDA kernels, SPTAGGpuPosting)" ON)
# SPTAGLibStatic always contains the host side of the QueryCache, which calls into the CUDA
# library, so a build without it cannot link. The option stays only to stop such a configure
# early.
if (NOT GPU_ROUTING)
    message(FATAL_ERROR "GPU-less builds are not supported: the QueryCache needs CUDA")
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
find_package(CUDAToolkit REQUIRED)

# kcnet split-plane adapters (remote posting reads through kcstore
# and the KcSearchServer serve mode). OFF builds exactly the targets above without any kcnet
# dependency. kcnet exposes only C headers and two shared libraries (libkcclient.so,
# libkcserve.so) built in another conda env; they are linked by absolute path and their own
# RUNPATH resolves gRPC.
option(RVECTOR_KC "Build the kcnet split-plane adapters (KcDataMode, KcSearchServer)" OFF)
if (RVECTOR_KC)
    set (KCNET_DIR "${PROJECT_SOURCE_DIR}/../kcnet" CACHE PATH "kcnet tree (include/ and build/)")
    set (KCNET_INCLUDE_DIR "${KCNET_DIR}/include")
    set (KCNET_CLIENT_LIBRARY "${KCNET_DIR}/build/libkcclient.so")
    set (KCNET_SERVE_LIBRARY "${KCNET_DIR}/build/libkcserve.so")
    if (NOT EXISTS "${KCNET_INCLUDE_DIR}/kc_client.h" OR
        NOT EXISTS "${KCNET_INCLUDE_DIR}/kc_serve.h")
        message(FATAL_ERROR "RVECTOR_KC: kcnet headers not found in ${KCNET_INCLUDE_DIR}")
    endif()
    message (STATUS "kcnet adapters ON: headers ${KCNET_INCLUDE_DIR}, libraries ${KCNET_DIR}/build")
endif()

option(LIBRARYONLY "LIBRARYONLY" OFF)
option(TBB "TBB" ON)

set (TBB_LIBRARIES "")
if (TBB)
    find_package(TBB REQUIRED)
    if (TBB_FOUND)
        list(APPEND TBB_LIBRARIES TBB::tbb)
        add_definitions(-DTBB)
    message (STATUS "Found TBB ${TBB_LIBRARIES}")
    else()
        message (FATAL_ERROR "Could not find TBB!")
    endif()
endif()

add_subdirectory (AnnService)
add_subdirectory (Test)
