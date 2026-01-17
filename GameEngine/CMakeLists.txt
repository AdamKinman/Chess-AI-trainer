cmake_minimum_required(VERSION 3.20)

project(GameEngine VERSION 0.0.1 LANGUAGES CXX)

option(GAMEENGINE_RUN_TESTS_AFTER_BUILD "Run unit tests automatically after building GameEngine" OFF)
option(GAMEENGINE_BUILD_PYTHON_MODULE "Build Python extension module (pybind11)" OFF)
option(GAMEENGINE_ENABLE_LTO "Enable Link-Time Optimization for Release builds" ON)

set(_gameengine_default_build_cli ON)
if(GAMEENGINE_BUILD_PYTHON_MODULE)
	set(_gameengine_default_build_cli OFF)
endif()
option(GAMEENGINE_BUILD_CLI "Build GameEngine CLI executable" ${_gameengine_default_build_cli})

# When building the Python extension (e.g. via scikit-build), tests are usually
# not intended to be compiled unless explicitly requested.
if(GAMEENGINE_BUILD_PYTHON_MODULE AND NOT DEFINED BUILD_TESTING)
	set(BUILD_TESTING OFF CACHE BOOL "Build tests" FORCE)
endif()

include(CTest)

# Enable interprocedural/link-time optimization for Release builds
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT ipo_output)

function(gameengine_enable_msvc_fs target)
	# MSVC can compile multiple translation units in parallel, which may cause
	# contention writing to the same .pdb. /FS serializes .pdb access and fixes
	# error C1041 in parallel builds.
	target_compile_options(${target} PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/FS>)
endfunction()

function(gameengine_enable_optimizations target)
	# Enable aggressive optimizations for Release builds
	if(MSVC)
		target_compile_options(${target} PRIVATE
			$<$<CONFIG:Release>:/O2 /Oi /Ot /GL /fp:fast /arch:AVX2>
			$<$<CONFIG:RelWithDebInfo>:/O2 /Oi /Ot /fp:fast>
		)
		target_link_options(${target} PRIVATE
			$<$<CONFIG:Release>:/LTCG>
		)
	else()
		target_compile_options(${target} PRIVATE
			$<$<CONFIG:Release>:-O3 -march=native -ffast-math -funroll-loops>
			$<$<CONFIG:RelWithDebInfo>:-O2 -march=native>
		)
	endif()
	
	# Enable LTO if supported and requested
	if(GAMEENGINE_ENABLE_LTO AND ipo_supported)
		set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
	endif()
endfunction()

# ============================================================================
# GameEngine Core Library
# ============================================================================
add_library(GameEngineCore
	src/GameEngine/Util.cpp
	src/GameEngine/Pieces.cpp
	src/GameEngine/Zobrist.cpp
	src/GameEngine/Board.cpp
	src/GameEngine/GameNode.cpp
	src/GameEngine/Game.cpp
)

gameengine_enable_msvc_fs(GameEngineCore)
gameengine_enable_optimizations(GameEngineCore)

target_include_directories(GameEngineCore PUBLIC
	$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(GameEngineCore PUBLIC cxx_std_17)

# ============================================================================
# MCTS Library
# ============================================================================
add_library(MCTSLib
	src/MCTS/NodePool.cpp
	src/MCTS/MCTS.cpp
	src/MCTS/MoveEncoder.cpp
	src/MCTS/SelfPlayWorker.cpp
)

target_include_directories(MCTSLib PUBLIC
	$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(MCTSLib PUBLIC GameEngineCore)

target_compile_features(MCTSLib PUBLIC cxx_std_17)

gameengine_enable_msvc_fs(MCTSLib)
gameengine_enable_optimizations(MCTSLib)

# ============================================================================
# CLI Executable
# ============================================================================
if(GAMEENGINE_BUILD_CLI)
	add_executable(GameEngine
		src/GameEngine/main.cpp
	)

	target_link_libraries(GameEngine PRIVATE GameEngineCore)
	gameengine_enable_msvc_fs(GameEngine)
	gameengine_enable_optimizations(GameEngine)
endif()

# ============================================================================
# Tests
# ============================================================================
if(BUILD_TESTING)
	add_executable(GameEngineTests
		test/GameTest.cpp
	)

	target_link_libraries(GameEngineTests PRIVATE GameEngineCore)
	gameengine_enable_msvc_fs(GameEngineTests)

	add_test(NAME GameEngineTests COMMAND $<TARGET_FILE:GameEngineTests>)

	add_executable(MCTSTests
		test/MCTSTest.cpp
	)

	target_link_libraries(MCTSTests PRIVATE MCTSLib)
	gameengine_enable_msvc_fs(MCTSTests)

	add_test(NAME MCTSTests COMMAND $<TARGET_FILE:MCTSTests>)

	# Run tests after building the test executable (non-standard; off by default).
	# Prefer invoking ctest explicitly, e.g. via: ctest -C <config> --output-on-failure
	if(GAMEENGINE_RUN_TESTS_AFTER_BUILD)
		add_custom_command(TARGET GameEngineTests POST_BUILD
			COMMAND ${CMAKE_CTEST_COMMAND} -C $<CONFIG> --output-on-failure
			WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
			COMMENT "Running unit tests (ctest)"
		)
	endif()
endif()

# ============================================================================
# Python Module (unified GameEnginePython with MCTS)
# ============================================================================
if(GAMEENGINE_BUILD_PYTHON_MODULE)
	# Enable position-independent code for shared library linking
	set_target_properties(GameEngineCore PROPERTIES POSITION_INDEPENDENT_CODE ON)
	set_target_properties(MCTSLib PROPERTIES POSITION_INDEPENDENT_CODE ON)

	find_package(pybind11 CONFIG QUIET)
	if(NOT pybind11_FOUND)
		include(FetchContent)
		FetchContent_Declare(
			pybind11
			GIT_REPOSITORY https://github.com/pybind/pybind11.git
			GIT_TAG v2.13.6
		)
		FetchContent_MakeAvailable(pybind11)
	endif()

	# Single unified Python module with both GameEngine and MCTS bindings
	pybind11_add_module(_GameEnginePython MODULE
		src/GameEngine/python_bindings.cpp
		src/MCTS/python_bindings.cpp
	)

	target_link_libraries(_GameEnginePython PRIVATE MCTSLib)
	gameengine_enable_msvc_fs(_GameEnginePython)

	set(gameengine_python_package_dir "GameEnginePython")

	install(TARGETS _GameEnginePython
		LIBRARY DESTINATION ${gameengine_python_package_dir}
		RUNTIME DESTINATION ${gameengine_python_package_dir}
		ARCHIVE DESTINATION ${gameengine_python_package_dir}
	)
endif()
