

// ROCm

#include <hip/hip_runtime.h>        // Includes the necessary HIP runtime functions
#include <hip/hip_math_constants.h> // For M_PI_F if needed, or define your own constants

#include <stdio.h>
#include <stdlib.h>    // For exit()
#include <cstdio>      // For printf

// Error checking macro
#define hipCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }

// Error type hipError_t
inline void gpuAssert( hipError_t code, const char *file, int line, bool abort=true )
{

   // Changed error type and error string function to HIP equivalents
   if ( code != hipSuccess )
   {

      fprintf( stderr,"GPUassert: %s %s %d\n", hipGetErrorString(code), file, line );
      if ( abort ) exit( code );
   }
}

// HIP Wrapper functions

// Wrapper for hipMalloc with error checking
extern "C" void my_hipMalloc( void** devicePtr, size_t size ) {

    // Allocate memory on the device
    hipError_t err = hipMalloc( (void**)devicePtr, size );
    // Check for errors
    hipCheckError(err);
}

// Wrapper for hipMemcpy with error checking
extern "C" void my_hipMemcpy( void* dst, const void* src, size_t count, hipMemcpyKind kind ) {

    // Copy memory between host and device
    hipError_t err = hipMemcpy( dst, src, count, kind );
    // Check for errors
    hipCheckError(err);
}

// Wrapper for hipMemcpy from host to device with error checking
extern "C" void my_hipMemcpy_host_to_device( void* dst, const void* src, size_t count ) {

    // Copy memory from host to device
    hipError_t err = hipMemcpy( dst, src, count, hipMemcpyHostToDevice );
    // Check for errors
    hipCheckError(err);
}

// Wrapper for hipMemcpy from device to host with error checking
extern "C" void my_hipMemcpy_device_to_host( void* dst, const void* src, size_t count ) {

    // Copy memory from device to host
    hipError_t err = hipMemcpy( dst, src, count, hipMemcpyDeviceToHost );
    // Check for errors
    hipCheckError(err);
}

// Wrapper for hipFree with error checking
extern "C" void my_hipFree( void* devicePtr ) {

    // Free memory on the device
    hipError_t err = hipFree( devicePtr );
    // Check for errors
    hipCheckError(err);
}

// Wrapper for hipDeviceSynchronize with error checking
extern "C" void my_hipDeviceSynchronize( ) {

    // Synchronize the device to ensure all preceding commands are complete
    hipError_t err = hipDeviceSynchronize( );
    // Check for errors
    hipCheckError(err);
}


// Wrapper for hipMemset with error checking
extern "C" void my_hipMemset( void* devPtr, int value, size_t count ) {

    // Set device memory to a specific value
    hipError_t err = hipMemset( devPtr, value, count );
    // Check for errors
    hipCheckError(err);
}


//
// The ROCm gpu Kernel
//

__global__ void add_kernel_hip(

    // Vec dimensions
    int a_len,
    int b_len,
    int c_len,

    // Vec values ptr
    float* a_f32,   // __restrict__
    float* b_f32,
    float* c_f32
)
{

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Print once per kernel launch ( thread 0 only )
    if ( idx == 0 ) {

        printf( "Hellop from HIP add kernel!\n\n" );
        printf( "Vector len: a = %d b = %d c = %d\n\n", a_len, b_len, c_len );
    }

    // Parallel vector add
    if ( idx < c_len ) {

        c_f32[ idx ] = a_f32[ idx ] + b_f32[ idx ];
    }
}


// Declare the HIP kernel function ( defined in the previous step )

__global__ void add_kernel_hip(

    // Vec dimensions
    int a_len,
    int b_len,
    int c_len,

    // Vec values ptr
    float* __restrict__ a_f32,
    float* __restrict__ b_f32,
    float* __restrict__ c_f32
);



//
// Launch HIP / ROCm Kernel.
//

// Function to launch the optimized SAR backprojection kernel
extern "C" void launch_add_kernel_hip(

    // Vec dimensions
    int a_len,
    int b_len,
    int c_len,

    // Vec values ptr
    float* __restrict__ vec_a_f32,
    float* __restrict__ vec_b_f32,
    float* __restrict__ vec_c_f32
)
{

    // Define thread block size and grid size ( dim3 works in HIP )
    // Good number for threads per block is 256, 512 something like that.
    // Can be 1D, 2D or 3D.
    dim3 threadsPerBlock( 256 );

    // dim3 threadsPerBlock( 16, 16 );   // 256 Threads in 2D


    dim3 numBlocks(
        (a_len + threadsPerBlock.x - 1) / threadsPerBlock.x
    );

    // Launch the optimized kernel using the same <<<...>>> syntax
    hipLaunchKernelGGL(

        add_kernel_hip,                     // Kernel function name
        numBlocks, threadsPerBlock, 0, 0,   // Grid, Block, Shared Mem, Stream

        // Kernel arguments
        a_len,
        b_len,
        c_len,

        vec_a_f32,
        vec_b_f32,
        vec_c_f32
    );

    // Check for kernel launch errors using HIP equivalents
    hipError_t err = hipGetLastError( );
    if ( err != hipSuccess )
    {

        printf( "Error launching add_kernel_hip: %s\n", hipGetErrorString(err) );
        return;
    }

    // Synchronize to wait for kernel completion using HIP equivalents
    err = hipDeviceSynchronize( );
    if ( err != hipSuccess )
    {

        printf( "Error synchronizing after add_kernel_hip: %s\n", hipGetErrorString(err) );
        return;
    }
}
