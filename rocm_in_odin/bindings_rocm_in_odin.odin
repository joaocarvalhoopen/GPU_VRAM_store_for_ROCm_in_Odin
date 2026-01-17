// bindings_rocm_in_odin.odin

package rocm_in_odin

import "core:fmt"
import "core:c"
import "core:slice"


// External C library import.
// The ROCm runtime library is 'amdhip64'
when ODIN_OS == .Linux do foreign import hip_lib { "lib_gpu_rocm.a", "system:amdhip64" }

foreign hip_lib {
    // HIP wrapper functions for memory management and data transfer
    my_hipMalloc :: proc "c" ( devicePtr : ^rawptr, size : int ) ---
    my_hipMemcpy_host_to_device :: proc "c" ( dst : rawptr, src : rawptr, count : int ) ---
    my_hipMemcpy_device_to_host :: proc "c" ( dst : rawptr, src : rawptr, count : int ) ---
    my_hipFree :: proc "c" ( devicePtr : rawptr ) ---
    my_hipDeviceSynchronize :: proc "c" ( ) ---
    my_hipMemset :: proc "c" ( devPtr : rawptr, value : int, count : int ) ---

    // Function to launch the add_kernel_hip
    launch_add_kernel_hip :: proc "c" (

        // Vec dimensions
        a_len : int,
        b_len : int,
        c_len : int,

        // Vec values ptr
        vec_a_f32 : [ ^ ]f32,    // rawptr
        vec_b_f32 : [ ^ ]f32,
        vec_c_f32 : [ ^ ]f32
    ) ---
}

test_rocm_in_odin :: proc ( ) {

    // vec_len
    N :: 16

    // Host allocations


    h_A : ^[ N ]f32 = new( [ N ]f32 )
    h_B : ^[ N ]f32 = new( [ N ]f32 )
    h_C : ^[ N ]f32 = new( [ N ]f32 )

    // Fill host data
    for i in 0 ..< len( h_A ) {

        h_A[ i ] = f32( i )
        h_B[ i ] = f32( 100 + i )
    }

    // Print input vectors
    print_vec( "vec_A", h_A[ : ] )
    print_vec( "vec_B", h_B[ : ] )

    // Device allocations

    d_A : [^]f32
    d_B : [^]f32
    d_C : [^]f32

    bytes_size : int = N * size_of( f32 )

    my_hipMalloc( cast( ^rawptr ) & d_A, bytes_size )
    my_hipMalloc( cast( ^rawptr ) & d_B, bytes_size )
    my_hipMalloc( cast( ^rawptr ) & d_C, bytes_size )

    // Copy host → device
    my_hipMemcpy_host_to_device( d_A, rawptr( h_A ), bytes_size )
    my_hipMemcpy_host_to_device( d_B, rawptr( h_B ), bytes_size )

    // Kernel launch

    launch_add_kernel_hip( N,
                           N,
                           N,
                           d_A,
                           d_B,
                           d_C )

    // Required for printf + kernel completion
    my_hipDeviceSynchronize( )

    // Copy result back
    my_hipMemcpy_device_to_host( rawptr( h_C ), rawptr( d_C ), bytes_size )

    // Print result
    print_vec( "vec_C", h_C[ : ] )

    // Cleanup
    my_hipFree( d_A )
    my_hipFree( d_B )
    my_hipFree( d_C )

    free( h_A )
    free( h_B )
    free( h_C )
}

print_vec :: proc ( vec_name : string,
                    vec      : [ ]f32 ) {

    fmt.printf( "%s : [", vec_name )

    for i in 0 ..< len( vec ) {

        if i == len( vec ) - 1 {

            fmt.printf( " %f", vec[ i ] )
        } else {

            fmt.printf( " %f,", vec[ i ] )
        }

    }

    fmt.printfln( " ]\n" )
}
