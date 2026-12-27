cmake_minimum_required(VERSION 3.24)
project(fermi VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Hardware-specialized for NVIDIA RTX 4060 Laptop GPU (SM 8.9 Ada Lovelace)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(fermi_core STATIC
    src/gguf.cpp
    src/bpe_tokenizer.cpp
    src/chat_format.cpp
    src/iq4_xs_avx512.cpp
    src/cpu_quant_vnni.cpp
    src/dense_ops.cpp
    src/cuda_mailbox.cu
    src/vram_slab.cu
    src/cuda_quant.cu
    src/cuda_engine_ops.cu
    src/cuda_prefill_ops.cu
    src/qwen4_model.cpp
    src/qwen4_engine.cpp
    src/qwen4_hybrid.cu
    src/inkling2_engine.cpp
    src/inkling2_cpu.cpp
    src/inkling2_gpu.cu
    src/inkling2_hybrid.cu
)

target_link_libraries(fermi_core PUBLIC CUDA::cublas)

target_include_directories(fermi_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(MSVC)
    # Zen 4 Ryzen 9 8945HS AVX-512 + fast FP + clean Windows headers
    target_compile_options(fermi_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /arch:AVX512 /W3 /permissive- /EHsc /bigobj /DNOMINMAX /DWIN32_LEAN_AND_MEAN>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=/EHsc -Xcompiler=/DNOMINMAX -Xcompiler=/DWIN32_LEAN_AND_MEAN>
    )
else()
    target_compile_options(fermi_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver4 -mavx512f -mavx512bw -mavx512vl -mavx512vbmi -Wall -Wextra>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    )
endif()

add_executable(fermi_phase1
    src/main.cpp
)

target_link_libraries(fermi_phase1 PRIVATE fermi_core)

if(MSVC)
    target_compile_options(fermi_phase1 PRIVATE /O2 /arch:AVX512 /W3 /permissive- /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()

add_executable(fermi_phase2
    src/phase2_test.cpp
)

target_link_libraries(fermi_phase2 PRIVATE fermi_core)

if(MSVC)
    target_compile_options(fermi_phase2 PRIVATE /O2 /arch:AVX512 /W3 /permissive- /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()

add_executable(fermi_phase3
    src/phase3_test.cpp
)

target_link_libraries(fermi_phase3 PRIVATE fermi_core)

if(MSVC)
    target_compile_options(fermi_phase3 PRIVATE /O2 /arch:AVX512 /W3 /permissive- /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()

add_executable(fermi_phase4
    src/phase4_test.cpp
)

target_link_libraries(fermi_phase4 PRIVATE fermi_core)

if(MSVC)
    target_compile_options(fermi_phase4 PRIVATE /O2 /arch:AVX512 /W3 /permissive- /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()

add_executable(fermi_server
    src/fermi_server.cpp
)

target_link_libraries(fermi_server PRIVATE fermi_core ws2_32)

if(MSVC)
    target_compile_options(fermi_server PRIVATE /O2 /arch:AVX512 /W3 /permissive- /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()

add_executable(fermi_inkling2_ref
    src/inkling2_ref_test.cpp
)

target_link_libraries(fermi_inkling2_ref PRIVATE fermi_core)

if(MSVC)
    target_compile_options(fermi_inkling2_ref PRIVATE /O2 /arch:AVX512 /W3 /permissive- /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()

add_executable(fermi_inkling2_kernels
    src/inkling2_kernel_test.cpp
)

target_link_libraries(fermi_inkling2_kernels PRIVATE fermi_core)

if(MSVC)
    target_compile_options(fermi_inkling2_kernels PRIVATE /O2 /arch:AVX512 /W3 /permissive- /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()

add_executable(fermi_inkling2_run
    src/inkling2_run.cpp
)

target_link_libraries(fermi_inkling2_run PRIVATE fermi_core)

if(MSVC)
    target_compile_options(fermi_inkling2_run PRIVATE /O2 /arch:AVX512 /W3 /permissive- /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()
