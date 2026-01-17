// To compile do:
//
// make gpu_roc_lib
// make opti_x86_rocm
//

package main

import "core:fmt"
import "core:math"

import rocm "./rocm_in_odin"

import gpu_vram_store "./gpu_vram_store_rocm"

main :: proc ( ) {

    fmt.println( "\n\nBegin lib gpu vram store in ROCm in Odin...\n\n" )

    // rocm.test_rocm_in_odin( )

    gpu_vram_store.test_gpu_vram_store_rocm_1_object_on_stack( )

    gpu_vram_store.test_gpu_vram_store_rocm_2_object_on_the_heap( )

    gpu_vram_store.test_gpu_vram_store_rocm_3_slice_on_the_heap( )

    fmt.println( "\n\n...end lib gpu vram store in ROCm in Odin.\n\n" )
}
