cmake_minimum_required(VERSION 3.20)
project(crl_dirp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ------------------------------------------------------------------------------
# Build options
# ------------------------------------------------------------------------------
option(CRL_BUILD_PPO   "Build LibTorch-backed PPO (DRL) benchmark" OFF)
option(CRL_BUILD_TESTS "Build CTest smoke tests" ON)

# Helper to apply strict warnings to our own targets (not third-party headers).
function(crl_set_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# ------------------------------------------------------------------------------
# Gurobi discovery (required)
# ------------------------------------------------------------------------------
if(DEFINED ENV{GUROBI_HOME} AND NOT DEFINED GUROBI_HOME)
    set(GUROBI_HOME "$ENV{GUROBI_HOME}")
endif()

find_path(GUROBI_INCLUDE_DIR
    NAMES gurobi_c++.h
    HINTS
        ${GUROBI_HOME}/include
        $ENV{GUROBI_HOME}/include
)

find_library(GUROBI_CXX_LIBRARY
    NAMES gurobi_c++ gurobi_g++8.5 gurobi_g++11.3
    HINTS
        ${GUROBI_HOME}/lib
        $ENV{GUROBI_HOME}/lib
)

find_library(GUROBI_C_LIBRARY
    NAMES gurobi120 gurobi110 gurobi100 gurobi95
    HINTS
        ${GUROBI_HOME}/lib
        $ENV{GUROBI_HOME}/lib
)

if(NOT GUROBI_INCLUDE_DIR OR NOT GUROBI_CXX_LIBRARY OR NOT GUROBI_C_LIBRARY)
    message(FATAL_ERROR
        "Gurobi was not found. "
        "Set GUROBI_HOME (or pass -DGUROBI_HOME=/path/to/gurobi)."
    )
endif()

message(STATUS "Gurobi include: ${GUROBI_INCLUDE_DIR}")
message(STATUS "Gurobi C++ lib: ${GUROBI_CXX_LIBRARY}")
message(STATUS "Gurobi C lib:   ${GUROBI_C_LIBRARY}")

# ------------------------------------------------------------------------------
# Core library + Exact Value Iteration
# ------------------------------------------------------------------------------
add_library(crl_dirp_core STATIC
    src/core/instance.cpp
    src/core/distributions.cpp
    src/core/state_info.cpp
    src/core/action_utils.cpp
    src/core/io_utils.cpp
    src/benchmarks/value_iteration.cpp
)
target_include_directories(crl_dirp_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
crl_set_warnings(crl_dirp_core)

# ------------------------------------------------------------------------------
# Gurobi-backed modules: CRL, LCRL, (s,S), PO2
# ------------------------------------------------------------------------------
add_library(crl_dirp_gurobi STATIC
    src/crl/mip_models.cpp
    src/crl/crl_learner.cpp
    src/crl/evaluator.cpp
    src/benchmarks/ss_policy.cpp
    src/benchmarks/power_of_two.cpp
)
target_include_directories(crl_dirp_gurobi
    SYSTEM PUBLIC ${GUROBI_INCLUDE_DIR}
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(crl_dirp_gurobi
    PUBLIC
        crl_dirp_core
        ${GUROBI_CXX_LIBRARY}
        ${GUROBI_C_LIBRARY}
)
if(UNIX AND NOT APPLE)
    target_link_libraries(crl_dirp_gurobi PUBLIC pthread dl)
endif()
crl_set_warnings(crl_dirp_gurobi)

# ------------------------------------------------------------------------------
# Optional LibTorch-backed PPO (DRL) benchmark
# ------------------------------------------------------------------------------
if(CRL_BUILD_PPO)
    find_package(Torch REQUIRED)
    message(STATUS "Found LibTorch: ${TORCH_INCLUDE_DIRS}")

    add_library(crl_dirp_ppo STATIC
        src/benchmarks/ppo_drl.cpp
    )
    target_include_directories(crl_dirp_ppo
        SYSTEM PUBLIC ${TORCH_INCLUDE_DIRS}
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(crl_dirp_ppo
        PUBLIC
            crl_dirp_core
            ${TORCH_LIBRARIES}
    )
    target_compile_definitions(crl_dirp_ppo PUBLIC CRL_HAS_PPO=1)
    crl_set_warnings(crl_dirp_ppo)
endif()

# ------------------------------------------------------------------------------
# Main CLI executable
# ------------------------------------------------------------------------------
add_executable(crl_dirp src/main.cpp)
target_link_libraries(crl_dirp PRIVATE crl_dirp_gurobi)
if(CRL_BUILD_PPO)
    target_link_libraries(crl_dirp PRIVATE crl_dirp_ppo)
endif()
crl_set_warnings(crl_dirp)

# ------------------------------------------------------------------------------
# Smoke tests
# ------------------------------------------------------------------------------
if(CRL_BUILD_TESTS)
    enable_testing()
    add_executable(crl_dirp_smoke_tests tests/smoke_tests.cpp)
    if(CRL_BUILD_PPO)
        target_link_libraries(crl_dirp_smoke_tests PRIVATE crl_dirp_ppo)
    else()
        target_link_libraries(crl_dirp_smoke_tests PRIVATE crl_dirp_core)
    endif()
    crl_set_warnings(crl_dirp_smoke_tests)
    add_test(NAME smoke_tests COMMAND crl_dirp_smoke_tests)
endif()
