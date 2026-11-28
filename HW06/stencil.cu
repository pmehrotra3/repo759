#include <cuda_runtime.h>
#include "stencil.cuh"


// Computes the convolution of image and mask, storing the result in output.
// Each thread should compute _one_ element of the output matrix.
// Shared memory should be allocated _dynamically_ only.
//
// image is an array of length n.
// mask is an array of length (2 * R + 1).
// output is an array of length n.
// All of them are in device memory
//
// Assumptions:
// - 1D configuration
// - blockDim.x >= 2 * R + 1
//
// The following should be stored/computed in shared memory:
// - The entire mask
// - The elements of image that are needed to compute the elements of output corresponding to the threads in the given block
// - The output image elements corresponding to the given block before it is written back to global memory
__global__ void stencil_kernel(const float* image, const float* mask, float* output, unsigned int n, unsigned int R){

    size_t global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int thread_idx = threadIdx.x;

    // shared memory: [ mask | image piece | output ]
    extern __shared__ float shared_mem[];
    float *s_mask = shared_mem;
    float *s_image = s_mask + (2 * R + 1);
    float *s_out = s_image + (blockDim.x + 2 * R);

    // load mask
    if (thread_idx < 2 * R + 1){
        s_mask[thread_idx] = mask[thread_idx];
    }

    // load image piece (R extra on each side), outside the image = 1
    long start = (long)blockIdx.x * blockDim.x - R;
    for (unsigned int k = thread_idx; k < blockDim.x + 2 * R; k += blockDim.x){
        long g = start + k;
        if (g >= 0 && g < n){
            s_image[k] = image[g];
        }
        else{
            s_image[k] = 1.0f;
        }
    }

    // wait until the whole block has loaded
    __syncthreads();

    // my output: neighbourhood times mask
    float sum = 0.0f;
    for (unsigned int j = 0; j <= 2 * R; j++){
        sum += s_image[thread_idx + j] * s_mask[j];
    }
    s_out[thread_idx] = sum;

    // write back (only real elements)
    if (global_idx < n){
        output[global_idx] = s_out[thread_idx];
    }
}

// Makes one call to stencil_kernel with threads_per_block threads per block.
// You can consider following the kernel call with cudaDeviceSynchronize (but if you use
// cudaEventSynchronize to time it, that call serves the same purpose as cudaDeviceSynchronize).
//
// Assumptions:
// - threads_per_block >= 2 * R + 1
void stencil(const float* image,
                      const float* mask,
                      float* output,
                      unsigned int n,
                      unsigned int R,
                      unsigned int threads_per_block){

    // one thread per output, rounded up
    size_t blocks = (n + threads_per_block - 1) / threads_per_block;

    // shared memory: mask + image piece + output
    size_t shared_mem_bytes = ((2 * R + 1) + (threads_per_block + 2 * R) + threads_per_block) * sizeof(float);

    stencil_kernel<<<blocks, threads_per_block, shared_mem_bytes>>>(image, mask, output, n, R);
    cudaDeviceSynchronize();
}
