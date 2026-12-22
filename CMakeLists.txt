cmake_minimum_required(VERSION 3.18)
project(lloyal_node)

# =============================================================================
# lloyal.node - N-API bindings for liblloyal + llama.cpp
# =============================================================================
#
# This CMakeLists.txt builds the native Node.js addon using cmake-js.
# It uses add_subdirectory() to build llama.cpp and liblloyal as part of
# a single CMake invocation, ensuring GPU library paths propagate correctly.
#
# Usage:
#   npx cmake-js compile                    # CPU build
#   npx cmake-js compile --CDGGML_CUDA=ON   # CUDA build
#   npx cmake-js compile --CDGGML_VULKAN=ON # Vulkan build
#   npx cmake-js compile --CDGGML_METAL=ON  # Metal build (macOS)
#

# =============================================================================
# C++ Standard
# =============================================================================

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# =============================================================================
# cmake-js Integration
# =============================================================================

# cmake-js provides these variables:
#   CMAKE_JS_INC  - Node.js include directories
#   CMAKE_JS_SRC  - Additional source files (if any)
#   CMAKE_JS_LIB  - Node.js library to link against

add_definitions(-DNAPI_VERSION=8)

# Find node-addon-api include directory
# node-addon-api provides napi.h which wraps the raw N-API
execute_process(
    COMMAND node -p "require('node-addon-api').include"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE NODE_ADDON_API_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
string(REPLACE "\"" "" NODE_ADDON_API_DIR ${NODE_ADDON_API_DIR})
message(STATUS "lloyal.node: node-addon-api include: ${NODE_ADDON_API_DIR}")

# =============================================================================
# Dependencies (Git Submodules)
# =============================================================================

set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp")
set(LIBLLOYAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/liblloyal")

if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "lloyal.node: llama.cpp submodule not found. Run 'git submodule update --init --recursive'")
endif()

if(NOT EXISTS "${LIBLLOYAL_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "lloyal.node: liblloyal submodule not found. Run 'git submodule update --init --recursive'")
endif()

message(STATUS "lloyal.node: Using llama.cpp from ${LLAMA_CPP_DIR}")
message(STATUS "lloyal.node: Using liblloyal from ${LIBLLOYAL_DIR}")

# Build llama.cpp (creates llama, ggml targets with GPU support if enabled)
# GPU backends are controlled via cmake-js flags:
#   --CDGGML_CUDA=ON    - NVIDIA CUDA
#   --CDGGML_VULKAN=ON  - AMD/Intel Vulkan
#   --CDGGML_METAL=ON   - Apple Metal

# Windows: Force static library build to avoid DLL initialization issues and CRT
# heap mismatches that cause silent crashes. This matches the llama.node reference.
if(WIN32)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
endif()

# Enable llama.cpp common library (normally only built for standalone)
# This provides chat template processing, batch utilities, JSON schema to grammar, etc.
set(LLAMA_BUILD_COMMON ON CACHE BOOL "Build llama.cpp common library" FORCE)

# Set RPATH globally BEFORE adding llama.cpp subdirectory
# This ensures ALL shared libraries (llama, ggml, ggml-*, gpu backends, etc.)
# inherit these settings automatically - no need to hardcode target names
if(APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path" CACHE STRING "RPATH for macOS" FORCE)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE CACHE BOOL "Use install RPATH during build" FORCE)
elseif(UNIX)
    set(CMAKE_INSTALL_RPATH "$ORIGIN" CACHE STRING "RPATH for Linux" FORCE)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE CACHE BOOL "Use install RPATH during build" FORCE)
endif()

# Pin CUDA architectures so GPU coverage is deterministic and decoupled from
# GGML_NATIVE. ggml-cuda derives CMAKE_CUDA_ARCHITECTURES from GGML_NATIVE:
# ON -> "native" (1 arch), OFF -> a full ~9-arch fat-binary list. Our AVX2 CPU
# floor (scripts/build.js) sets GGML_NATIVE=OFF for x64, which would otherwise
# expand the CUDA build ~4x. Controlled list: PTX for Turing+ (back-compat via
# JIT) and native SASS for the common Ampere/Ada GPUs; tunable. See lloyal.node#36.
if(GGML_CUDA AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # INTERIM (npm-publishable): one real arch keeps libggml-cuda under npm's
    # ~384MB publish ceiling. 86-real = native for the reporter's RTX 3080 and the
    # common Ampere installed base; 61-virtual = Pascal+ PTX floor so Ada/L4,
    # Hopper, and Blackwell (sm_120 / Spark sm_121) all JIT forward from PTX;
    # 90-virtual = recent PTX for cleaner JIT on Blackwell. Full native multi-arch
    # coverage ships out-of-band via the signed artifact channel (lloyal.node#38).
    set(CMAKE_CUDA_ARCHITECTURES "61-virtual;86-real;90-virtual"
        CACHE STRING "lloyal.node CUDA arch coverage (interim; full native via #38)")
    message(STATUS "lloyal.node: CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
endif()

# mtmd is a library of this addon; its video support is a compile definition
# only (video decoding shells out to an ffmpeg binary at runtime): keep it off
# for a deterministic surface.
set(LLAMA_BUILD_MTMD ON CACHE BOOL "Build the mtmd library" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "mtmd video support (runtime ffmpeg)" FORCE)
add_subdirectory(${LLAMA_CPP_DIR} llama.cpp)

# Pinned llama.cpp's clef.cpp calls std::find without including <algorithm>;
# libstdc++ C++20 (GCC 14+) no longer supplies it transitively. clef.cpp is in
# llama.cpp/src/CMakeLists.txt's models glob for the `llama` target (compiled
# in its unity batches), so include <algorithm> for that target on GNU >= 14
# without patching the submodule.
if(TARGET llama AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
   AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14)
    target_compile_options(llama PRIVATE $<$<COMPILE_LANGUAGE:CXX>:SHELL:-include algorithm>)
endif()

# MSVC C++20 char8_t workaround: llama.cpp uses u8"" literals which MSVC treats
# as char8_t[] in C++20, but then passes to functions expecting const char*.
# Apply /Zc:char8_t- ONLY to llama.cpp targets, not globally (would break nlohmann/json).
if(MSVC)
    # Apply to all llama.cpp library targets
    if(TARGET llama)
        target_compile_options(llama PRIVATE /Zc:char8_t-)
    endif()
    if(TARGET ggml)
        target_compile_options(ggml PRIVATE /Zc:char8_t-)
    endif()
    if(TARGET ggml-base)
        target_compile_options(ggml-base PRIVATE /Zc:char8_t-)
    endif()
    if(TARGET ggml-cpu)
        target_compile_options(ggml-cpu PRIVATE /Zc:char8_t-)
    endif()
endif()

# =============================================================================
# mtmd (multimodal: clip/projector encode + media tokenization)
# =============================================================================
# Built by llama.cpp itself, inside its own directory scope, where the version
# variables its target properties read are defined. Adding tools/mtmd from here
# leaves those unset and names the library libmtmd.so.SOVERSION, which the
# Linux package filter drops. Its CLI targets are gated on LLAMA_BUILD_TOOLS,
# which stays off, so only the library is built.
if(MSVC AND TARGET mtmd)
    # Same u8"" literal workaround as the llama.cpp targets above.
    target_compile_options(mtmd PRIVATE /Zc:char8_t-)
endif()

# Build liblloyal (INTERFACE library, links llama transitively)
# This also sets up the llama/llama.h include structure automatically
add_subdirectory(${LIBLLOYAL_DIR} liblloyal)

# =============================================================================
# md4c (Markdown parser for structure extraction)
# =============================================================================

include(FetchContent)
FetchContent_Declare(
  md4c
  GIT_REPOSITORY https://github.com/mity/md4c
  GIT_TAG        release-0.5.2
)
set(BUILD_MD2HTML_EXECUTABLE OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(md4c)
FetchContent_GetProperties(md4c)
set(MD4C_INCLUDE_DIR "${md4c_SOURCE_DIR}/src")

# =============================================================================
# Addon Sources
# =============================================================================

set(ADDON_SOURCES
    src/binding.cpp
    src/ChatParser.cpp
    src/BackendManager.cpp
    src/SessionContext.cpp
    src/Util.cpp
)

# =============================================================================
# Create N-API Addon Module
# =============================================================================

add_library(${PROJECT_NAME} MODULE ${ADDON_SOURCES} ${CMAKE_JS_SRC})

# BACKEND_DL flavor (set by scripts/build.js under LLOYAL_BACKEND_DL=1):
# compiles BackendManager's resolveBackends seam — dlopen backend modules
# from the addon's own directory strictly BEFORE llama_backend_init(). The
# npm flavor never defines this; its statically-registered backends need no
# discovery. GGML_BACKEND_DL/BUILD_SHARED_LIBS/GGML_CPU_ALL_VARIANTS and
# the explicit CMAKE_CUDA_ARCHITECTURES list are all passed by build.js —
# the explicit arch pass bypasses the interim pin above by construction
# (it fires only when nothing is defined).
option(LLOYAL_BACKEND_DL "Build the BACKEND_DL flavor (runtime dlopen backend selection)" OFF)
if(LLOYAL_BACKEND_DL)
    target_compile_definitions(${PROJECT_NAME} PRIVATE LLOYAL_BACKEND_DL)
endif()

# Include directories
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_JS_INC}
    ${NODE_ADDON_API_DIR}
    ${MD4C_INCLUDE_DIR}
    src
)

# Link libraries
# liblloyal::liblloyal transitively brings:
#   - llama (and ggml, and GPU deps like CUDA::cudart)
#   - The llama/llama.h include structure we created
# llama-common is llama.cpp's common library (chat templates, batch utils, etc.).
# Renamed from 'common' → 'llama-common' at b9100+; backward-compat preserved.
if(TARGET llama-common)
    set(LLAMA_COMMON_TARGET llama-common)
else()
    set(LLAMA_COMMON_TARGET common)
endif()

target_link_libraries(${PROJECT_NAME} PRIVATE
    liblloyal::liblloyal
    ${LLAMA_COMMON_TARGET}
    mtmd
    md4c
    ${CMAKE_JS_LIB}
)

# =============================================================================
# Node Addon Properties
# =============================================================================

set_target_properties(${PROJECT_NAME} PROPERTIES
    PREFIX ""
    SUFFIX ".node"
    OUTPUT_NAME "lloyal"
)

# =============================================================================
# Platform-Specific Configuration
# =============================================================================

if(APPLE)
    # macOS: Allow undefined symbols (N-API) to be resolved at runtime by Node.js
    # cmake-js sets CMAKE_SHARED_LINKER_FLAGS, but MODULE libraries need this in
    # CMAKE_MODULE_LINKER_FLAGS or directly on the target
    target_link_options(${PROJECT_NAME} PRIVATE -undefined dynamic_lookup)
    
    # macOS frameworks
    target_link_libraries(${PROJECT_NAME} PRIVATE
        "-framework Foundation"
        "-framework Accelerate"
    )
    
    # Metal framework when GPU enabled
    if(GGML_METAL)
        target_link_libraries(${PROJECT_NAME} PRIVATE "-framework Metal")
    endif()
    
    # RPATH for finding libllama.dylib at runtime
    set_target_properties(${PROJECT_NAME} PROPERTIES
        INSTALL_RPATH "@loader_path"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    
elseif(UNIX)
    # Linux RPATH
    set_target_properties(${PROJECT_NAME} PROPERTIES
        INSTALL_RPATH "$ORIGIN"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    
elseif(MSVC)
    # Windows: ensure .node (MODULE) and DLLs (RUNTIME) are in correct directory
    # Disable per-config subdirectories to avoid build/Release/Release nesting
    set_target_properties(${PROJECT_NAME} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Release
        LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/Release
        LIBRARY_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/Debug
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Release
        RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/Release
        RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/Debug
    )
endif()

# =============================================================================
# Post-Build: Copy Shared Libraries
# =============================================================================
# Copy llama.cpp shared libraries to the same directory as the .node file.
# This is required because RPATH is set to @loader_path / $ORIGIN (same directory).
#
# llama.cpp sets SOVERSION on all shared targets, producing versioned filenames:
#   macOS: libllama.0.0.X.dylib (real), libllama.0.dylib (soname), libllama.dylib (linker)
#   Linux: libllama.so.0.0.X (real), libllama.so.0 (soname), libllama.so (linker)
# The binary's load command references the SONAME (e.g., @rpath/libllama.0.dylib),
# so all three variants must be present for runtime loading to succeed.
#
# Note: On Windows, BUILD_SHARED_LIBS=OFF (static linking), so this section is skipped.

if(BUILD_SHARED_LIBS)
    # Copy each shared lib's SONAME file (e.g. libllama.0.dylib / libggml.so.0)
    # next to the .node so the @loader_path/$ORIGIN RPATH resolves it. ONLY the
    # SONAME is needed: the addon's load commands reference libX.0.dylib / libX.so.0,
    # never the linker (libX.dylib) or fully-versioned (libX.0.0.X) names (verified
    # via `otool -L`). Copying just the SONAME also avoids tripling every lib —
    # `copy_if_different` dereferences the SOVERSION symlinks, so emitting
    # TARGET_FILE + SONAME + LINKER wrote three identical real files (3x566MB for
    # libggml-cuda alone). Symlinks are intentionally avoided: they require admin /
    # Developer Mode on Windows (see liblloyal/CMakeLists.txt). This block is
    # Linux/macOS only (Windows links statically; SONAMEs don't apply to DLLs).
    foreach(_lib IN ITEMS llama ${LLAMA_COMMON_TARGET} mtmd ggml ggml-base ggml-cpu ggml-metal ggml-cuda ggml-vulkan ggml-blas)
        if(TARGET ${_lib})
            get_target_property(_lloyal_lib_type ${_lib} TYPE)
            if(_lloyal_lib_type STREQUAL "SHARED_LIBRARY")
                add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_SONAME_FILE:${_lib}>
                        $<TARGET_FILE_DIR:${PROJECT_NAME}>
                    COMMENT "Copying ${_lib} (soname) to output directory"
                )
            endif()
        endif()
    endforeach()
endif()

# =============================================================================
# Status Messages
# =============================================================================

message(STATUS "lloyal.node configured:")
message(STATUS "  llama.cpp: ${LLAMA_CPP_DIR}")
message(STATUS "  liblloyal: ${LIBLLOYAL_DIR}")
message(STATUS "  C++ Standard: C++20")
if(GGML_CUDA)
    message(STATUS "  GPU Backend: CUDA")
elseif(GGML_VULKAN)
    message(STATUS "  GPU Backend: Vulkan")
elseif(GGML_METAL)
    message(STATUS "  GPU Backend: Metal")
else()
    message(STATUS "  GPU Backend: None (CPU only)")
endif()
