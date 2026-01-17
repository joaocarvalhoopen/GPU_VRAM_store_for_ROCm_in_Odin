# Define the ROCm library path variable
ROCM_LIB_PATH := /opt/rocm/lib

# Compilation and linkage of Odin code with AMD ROCm Kernel lib.

all_x86_rocm:
	odin build . -out:gpu_vram_store_rocm.exe --debug -extra-linker-flags:" -L$(ROCM_LIB_PATH) -lamdhip64 -ldl"

opti_x86_rocm:
	odin build . -out:gpu_vram_store_rocm.exe -o:speed -extra-linker-flags:"-v -L$(ROCM_LIB_PATH) -lamdhip64 -ldl"

opti_max_x86_rocm:
	odin build . -out:gpu_vram_store_rocm.exe -o:aggressive -microarch:native -no-bounds-check -disable-assert -no-type-assert -extra-linker-flags:" -L$(ROCM_LIB_PATH) -lamdhip64 -ldl"

clean:
	rm -f gpu_vram_store_rocm.exe \
	./rocm_in_odin/lib_gpu_rocm.a \
	./rocm_in_odin/lib_gpu_rocm.o

run:
	./gpu_vram_store_rocm.exe


# Compilation of AMD ROCm Kernel lib

# Define the ROCm target architecture codename
# RDNA4  AMD Radeon 9070xt 16 GB RAM
ROCM_ARCH := gfx1201

# The new target for the ROCm library object file
gpu_rocm_lib: ./rocm_in_odin/lib_gpu_rocm.a

./rocm_in_odin/lib_gpu_rocm.a: ./rocm_in_odin/lib_gpu_rocm.o
	ar crv ./rocm_in_odin/lib_gpu_rocm.a ./rocm_in_odin/lib_gpu_rocm.o

./rocm_in_odin/lib_gpu_rocm.o: ./rocm_in_odin/lib_gpu_rocm.hip
	# For any ROCm GPU
	# hipcc -c ./rocm_in_odin/lib_gpu_rocm.hip -o ./rocm_in_odin/lib_gpu_rocm.o
	# ROCm Compilation for RDNA 4 ( Radeon 9070 XT )
	hipcc --offload-arch=$(ROCM_ARCH) -c ./rocm_in_odin/lib_gpu_rocm.hip -o ./rocm_in_odin/lib_gpu_rocm.o -O3
	# hipcc --offload-arch=$(ROCM_ARCH) -c ./rocm_in_odin/lib_gpu_rocm.hip -o ./rocm_in_odin/lib_gpu_rocm.o -O3 -ffast-math
