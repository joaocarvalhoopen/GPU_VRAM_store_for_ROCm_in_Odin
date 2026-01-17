package gpu_vram_store_rocm

import "core:crypto/deoxysii"
import "core:fmt"
import "core:math"
import "core:os"
import "core:mem"
import "core:slice"

import hip "../rocm_in_odin"

// Error codes
Vram_status :: enum {

    VRAM_OK                           = 0,
    VRAM_ERR_NOT_ALLOCATED            = 1,
    VRAM_ERR_HOST_INTERNAL_ALLOCATION = 2,
    VRAM_ERR_INVALID_HANDLER_STATE    = 3,
    VRAM_ERR_INVALID_ARG              = 4,
    VRAM_ERR_HIP                      = 5,
    VRAM_ERR_OVERFLOW                 = 6
}

Handle_state :: enum {

	CLEAN     = 0,
	ALLOCATED = 1,
}

// Handle to an allocated VRAM object
Vram_handle :: struct {

    vram_ptr   : [^]u8,
    bytes_size : int,
    state      : Handle_state
}

Vram_handle_slice :: struct {

    vram_ptr   : [^]u8,
    bytes_size : int,
    length     : int,
    state      : Handle_state
}

// Vram_handle :: ^_Vram_handle

vram_status_string :: proc ( st : Vram_status ) ->
                  string {

    switch st {
        case .VRAM_OK                           : return "VRAM_OK"
        case .VRAM_ERR_NOT_ALLOCATED            : return "VRAM_ERROR_NOT_ALLOCATED"
        case .VRAM_ERR_HOST_INTERNAL_ALLOCATION : return "VRAM_ERR_HOST_INTERNAL_ALLOCATION"
        case .VRAM_ERR_INVALID_HANDLER_STATE    : return "VRAM_ERR_INVALID_HANDLER_STATE"
        case .VRAM_ERR_INVALID_ARG              : return "VRAM_ERR_INVALID_ARG"
        case .VRAM_ERR_HIP                      : return "VRAM_ERR_HIP"
        case .VRAM_ERR_OVERFLOW                 : return "VRAM_ERR_OVERFLOW"
        case                                    : return "VRAM_ERR_UNKNOWN"
    }
}


vram_put_obj :: proc ( dev_handle : ^Vram_handle,
                       src_host   : ^$T ) ->
                     ( err : Vram_status,
                       msg : string ) {

    if src_host == nil {

      	return .VRAM_ERR_INVALID_ARG,
               "ERROR : in vram_put( ) - src_host is nil.";
    }

    bytes_size  : int = size_of( T )

    src_host_ptr : rawptr = rawptr( src_host )

    if dev_handle.state == .CLEAN {

	    // Device allocations
	    //  dev_handle.vram_ptr : [^]u8

	    hip.my_hipMalloc( cast( ^rawptr ) & ( dev_handle.vram_ptr ), bytes_size )

		dev_handle.bytes_size = bytes_size
		dev_handle.state      = .ALLOCATED
	}

    // Copy host → device
    hip.my_hipMemcpy_host_to_device( dev_handle.vram_ptr, rawptr( src_host_ptr ), bytes_size )

    // TODO: error handling
    return .VRAM_OK, "Success"
}

vram_get_obj :: proc ( dev_handle : ^Vram_handle,
                       dst_host   : ^$T ) ->
                     ( err : Vram_status,
                       msg : string ) {

    if dst_host == nil {

       	return .VRAM_ERR_INVALID_ARG,
               "ERROR : in vram_get( ) - dst_host is nil."
    }

    if dev_handle.state == .CLEAN {

   		return .VRAM_ERR_INVALID_HANDLER_STATE,
               "ERROR : in vram_get( ) - the obje with this handler has not been put in the VRAM previouslly " +
               "or the handler has been previouslly vram_free_obj( )."
    }

    if dev_handle.bytes_size == 0 {

       	return .VRAM_ERR_INVALID_HANDLER_STATE,
               "ERROR : in vram_get( ) - the handler has byte_size = 0."
    }

    // h_C : [^]u8

    dst_host_ptr : rawptr = rawptr( dst_host )

    // Copy result back
    hip.my_hipMemcpy_device_to_host( rawptr( dst_host_ptr ), rawptr( dev_handle.vram_ptr ), dev_handle.bytes_size )

    // TODO: error handling
    return .VRAM_OK, "Success"
}

vram_put_slice :: proc ( dev_handle : ^Vram_handle_slice,
                         src_host   : [ ]$E )  ->
                       ( err : Vram_status,
                         msg : string ) {

    if src_host == nil {

      	return .VRAM_ERR_INVALID_ARG,
               "ERROR : in vram_put_slice( ) - src_host slice is nil.";
    }

    if len( src_host ) == 0 {

      	return .VRAM_ERR_INVALID_ARG,
               "ERROR : in vram_put_slice( ) - len( src_host slice ) is 0 .";
    }

   if  dev_handle.state == .ALLOCATED && dev_handle.length != len( src_host ) {

		// Free device memory
        hip.my_hipFree( rawptr( dev_handle.vram_ptr ) )

        dev_handle.state = .CLEAN
    }

    bytes_size  : int = len( src_host ) * size_of( E )

    if dev_handle.state == .CLEAN {

	    // Device allocations
	    //  dev_handle.vram_ptr : [^]u8

	    hip.my_hipMalloc( cast( ^rawptr ) & ( dev_handle.vram_ptr ), bytes_size )

		dev_handle.bytes_size = bytes_size
		dev_handle.length     = len( src_host )
		dev_handle.state      = .ALLOCATED
	}

    // Copy host → device
    src_host_ptr : rawptr = rawptr( & src_host[ 0 ] )

    hip.my_hipMemcpy_host_to_device( dev_handle.vram_ptr, src_host_ptr, bytes_size )

    // TODO: error handling
    return .VRAM_OK, "Success"
}

vram_get_slice :: proc ( dev_handle : ^Vram_handle_slice,
                         dst_host   : ^[ ]$E ) ->
                       ( err : Vram_status,
                         msg : string ) {

    if dst_host == nil {

       	return .VRAM_ERR_INVALID_ARG,
               "ERROR : in vram_get_slice( ) - dst_host slice is nil."
    }

    if dev_handle.state == .CLEAN {

   		return .VRAM_ERR_INVALID_HANDLER_STATE,
               "ERROR : in vram_get_slice( ) - the obje with this handler slice has not been put in the VRAM previouslly " +
               "or the handler has been previouslly vram_free_slice( )."
    }

    if dev_handle.bytes_size == 0 {

       	return .VRAM_ERR_INVALID_HANDLER_STATE,
               "ERROR : in vram_get_slice( ) - the handler slice has byte_size = 0."
    }

    if dev_handle.length == 0 {

       	return .VRAM_ERR_INVALID_HANDLER_STATE,
               "ERROR : in vram_get_slice( ) - the handler slice has lenght = 0."
    }

    // h_C : [^]u8

    if len( dst_host^ ) < dev_handle.length {

    	delete( dst_host^ )

     	dst_host^ = make( [ ]E, dev_handle.length )
      	if dst_host^ == nil {

	   		return .VRAM_ERR_HOST_INTERNAL_ALLOCATION,
			   "ERROR : in vram_get_slice( ) - make( ) of [ ]E slice was invalid while allocating new slice in host, to copy to."
		}

	} else if len( dst_host^ ) > dev_handle.length {

		// Resize to the correct length
		dst_host^ = dst_host^[  : dev_handle.length ]
	}

    dst_host_ptr : rawptr = rawptr( &( dst_host^[ 0 ] ) )

    // Copy result back
    hip.my_hipMemcpy_device_to_host( dst_host_ptr, rawptr( dev_handle.vram_ptr ), dev_handle.bytes_size )

    // TODO: error handling
    return .VRAM_OK, "Success"
}

vram_free_obj :: proc ( dev_handle : ^Vram_handle ) ->
                      ( err : Vram_status,
                        msg : string ) {

    if dev_handle == nil {

       	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_obj( ) - dev_handle ptr is nil."
    }

    if dev_handle.state == .CLEAN {

       	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_obj( ) - dev_handle.state is NOT ALLOCATED."
    }

    if dev_handle.vram_ptr == nil {

	   	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_obj( ) - dev_handle.vram_ptr is nil."
	}

	if dev_handle.bytes_size == 0 {

	   	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_obj( ) - dev_handle.bytes_size is zero."
	}

	// Free device memory
    hip.my_hipFree( rawptr( dev_handle.vram_ptr ) )

    dev_handle.vram_ptr   = nil
    dev_handle.bytes_size = 0
    dev_handle.state      = .CLEAN

    // TODO: error handling
    return .VRAM_OK, "Success"
}

vram_free_slice :: proc ( dev_handle : ^Vram_handle_slice ) ->
                        ( err : Vram_status,
                          msg : string ) {

    if dev_handle == nil {

       	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_slice( ) - dev_handle_slice ptr is nil."
    }

    if dev_handle.state == .CLEAN {

       	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_slice( ) - dev_handle.state is NOT ALLOCATED."
    }

    if dev_handle.vram_ptr == nil {

	   	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_slice( ) - dev_handle.vram_ptr is nil."
	}

	if dev_handle.bytes_size == 0 {

	   	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_slice( ) - dev_handle.bytes_size is zero."
	}

	if dev_handle.length == 0 {

	   	return .VRAM_ERR_INVALID_ARG,
			   "ERROR : in vram_free_slice( ) - dev_handle.length is 0 ."
	}

	// Free device memory
    hip.my_hipFree( rawptr( dev_handle.vram_ptr ) )

    dev_handle.vram_ptr   = nil
    dev_handle.bytes_size = 0
    dev_handle.length     = 0
    dev_handle.state      = .CLEAN

    // TODO: error handling
    return .VRAM_OK, "Success"
}


// --------------------------------------------------------

My_struct :: struct {

	a     : int,
    b     : f64,
    c_arr : [ 10 ]int,
}

die :: proc ( err : Vram_status,
	          msg : string ) {

    if err == .VRAM_OK {

    	return
    }
    fmt.printfln( "%s: %s\n", vram_status_string( err ), msg,  )
    os.exit( -1 )
}

test_gpu_vram_store_rocm_1_object_on_stack :: proc ( ) {

	fmt.printfln( "\n\n===> TEST 1\n\n" )

    // Store a struct
    s : My_struct = My_struct{

    	a     = 42,
        b     = 3.5,
        c_arr = [ 10 ]int{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
    }

    fmt.printfln( "s : My_struct : %v\n", s )



    // Store in GPU VRAM

    handle_vram_s : Vram_handle

    err_1 : Vram_status
    msg_1 : string

    err_1, msg_1 = vram_put_obj( & handle_vram_s, & s )
    die( err_1, msg_1 )

    fmt.printfln( "After vram_put_obj( )\n" )

    // Overwrite host data to prove we get it back
    mem.set( & s, 0, size_of( s ) )

    fmt.printfln( "After put set all zeros - s : My_struct : %v\n", s )

    err_1, msg_1 = vram_get_obj( & handle_vram_s, & s )
    die( err_1, msg_1 )

    fmt.printfln( "After get all data from vram_get_obj   s : My_struct : %v\n", s )

    // Change the values of s so that we can make a new put.
    s.a = 1000
	s.b = 2000
	for i in 0 ..< 10 {

		s.c_arr[ i ] = -1
	}

	fmt.printfln( "After changed the data on the host before vram_put_obj   s : My_struct : %v\n", s )

    err_1, msg_1 = vram_put_obj( & handle_vram_s, & s )
    die( err_1, msg_1 )


    fmt.printfln( "After put  again with vram_put_obj changed value   s : My_struct : %v\n", s )

    // Overwrite host data to prove we get it back
    mem.set( & s, 0, size_of( s ) )

    fmt.printfln( "After put set all zeros - s : My_struct : %v\n", s )


    err_1, msg_1 = vram_get_obj( & handle_vram_s, & s )
    die( err_1, msg_1 )

    fmt.printfln( "After get all data second time from vram_get_obj   s : My_struct : %v\n", s )

    err_1, msg_1 = vram_free_obj( & handle_vram_s )
    die( err_1, msg_1 )

    err_1, msg_1 = vram_get_obj( & handle_vram_s, & s )
    // die( err_1, msg_1 )
    if err_1 == .VRAM_ERR_INVALID_HANDLER_STATE {

		fmt.printfln( "Expected error after vrm_free_obj( ) vram_get_obj( ) : %s: %s\n", vram_status_string( err_1 ), msg_1,  )
	}

}

// Now with dealocating the object on the host to save memory on the host,
// by deleting the object.
test_gpu_vram_store_rocm_2_object_on_the_heap :: proc ( ) {

	fmt.printfln( "\n\n===> TEST 2\n\n" )

	// Allocate the object memory on the host.
	s_a : ^My_struct = new( My_struct )

    s_a^ = My_struct{

    	a     = 42,
        b     = 3.5,
        c_arr = [ 10 ]int{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
    }

    fmt.printfln( "Before vram_put_obj( ), the struct s_a is filled data  s_a : My_struct : %v\n", s_a )

    handle_vram_s : Vram_handle

    err_2 : Vram_status
    msg_2 : string

    // Put the object on the GPU memory.
    err_2, msg_2 = vram_put_obj( & handle_vram_s, s_a )
    die( err_2, msg_2 )

    fmt.printfln( "After vram_put_obj( )  s_a that stored a copy of s_a in the GPU VRAM memory.\n" )

    // Free the host object memory.
    free( s_a )

    fmt.printfln( "In the host free( s_a ) the host object memory after vram_put_obj( ), so that we can have more memory available on our system.\n" )



    // The host cpu would make other computations here...
    // and use all its host memory to the fullest.


    fmt.printfln( "In the host allocate again the memory for the object.\n" )

    s_b : ^My_struct = new( My_struct )


    err_2, msg_2 = vram_get_obj( & handle_vram_s, s_b )
    die( err_2, msg_2 )

    fmt.printfln( "After get all data from vram_get_obj   s_b : My_struct : %v\n", s_b )

    err_2, msg_2 = vram_free_obj( & handle_vram_s )
    die( err_2, msg_2 )

    // Free the host object 2 memory.
    free( s_b )
}

test_gpu_vram_store_rocm_3_slice_on_the_heap :: proc ( ) {

	fmt.printfln( "\n\n===> TEST 3\n\n" )

    // Store a struct
    n : int = 10
    my_slice : [ ]int = make( [ ]int, n )

    // Fill the slice
    for i in 0 ..< n {

   		my_slice[ i ] = i
	}

    fmt.printfln( "my_slice : [ ]int with %d element s : %v\n", n, my_slice )

    // Store in GPU VRAM
    handle_vram_my_slice : Vram_handle_slice

    err_1 : Vram_status
    msg_1 : string

    err_1, msg_1 = vram_put_slice( & handle_vram_my_slice, my_slice )
    die( err_1, msg_1 )

    fmt.printfln( "After vram_put_slice( my_slice ) \n" )

    // Overwrite host data to prove we get it back
    mem.set( & my_slice[ 0 ], 0, len( my_slice ) * size_of( int ) )

    // And reduce the size of the slice so that it must be free( )
    // and a new one has to be allocated to put in the host the
    // bigger previous vram stored slice.

    my_slice = my_slice[  : len( my_slice ) / 2 ]

    fmt.printfln( "After put set all zeros and reduce the size of the slice - my_slice : [ ]int : %v\n", my_slice )

    err_1, msg_1 = vram_get_slice( & handle_vram_my_slice, & my_slice )
    die( err_1, msg_1 )

    fmt.printfln( "After get all data from vram_get_obj   my_slice : [ ]int : %v\n", my_slice )

    // Change the values of s so that we can make a new put.


    // Overwrite host data to prove we get it back
    // mem.set( & my_slice[ 0 ], 0, len( my_slice ) * size_of( int ) )
    slice.fill( my_slice, 3 )

    my_slice = my_slice[  : len( my_slice ) / 2 ]

    fmt.printfln( "After changed the data on the host before vram_put_slice   my_slice : [ ]int : %v\n", my_slice )

    err_1, msg_1 = vram_put_slice( & handle_vram_my_slice, my_slice )
    die( err_1, msg_1 )

    fmt.printfln( "After put  again with vram_put_my_slice changed value   my_slice : [ ]int : %v\n", my_slice )

    delete( my_slice )

    // To high memory usage on the host, we delete the slice on the host so we
    // have more until 16 GB memory available on the host.
    // When we are finished with other host computations, we get again the slice
    // from the GPU VRAM.

    my_slice_b := make( [ ]int, n )

    fmt.printfln( "After on the host delete( my_slice ) and allocating a new one in the host memory in a different region of memory with 10 elements my_slice_b = %v.\n",
                  my_slice_b )

    err_1, msg_1 = vram_get_slice( & handle_vram_my_slice, & my_slice_b )
    die( err_1, msg_1 )

    fmt.printfln( "After vram_get_slice( ) my_slice_b = %v.\n",
                  my_slice_b )

    err_1, msg_1 = vram_free_slice( & handle_vram_my_slice )
    die( err_1, msg_1 )

    fmt.printfln( "After vram_free_slice( )\n" )

    err_1, msg_1 = vram_get_slice( & handle_vram_my_slice, & my_slice_b )
    // die( err_1, msg_1 )
    if err_1 == .VRAM_ERR_INVALID_HANDLER_STATE {

		fmt.printfln( "Expected error after free vram_get_slice : %s: %s\n", vram_status_string( err_1 ), msg_1,  )
	}

}
