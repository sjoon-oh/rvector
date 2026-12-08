# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# RVector benchmark drivers. They need no GoogleTest and use the Boost libraries found by the
# top-level CMakeLists.txt; library-only builds do not create them.
if (NOT LIBRARYONLY)
    add_subdirectory(benchmark)
endif()

# The KcSearchServer serve mode (only with RVECTOR_KC).
if (RVECTOR_KC AND NOT LIBRARYONLY)
    add_subdirectory(kc)
endif()
