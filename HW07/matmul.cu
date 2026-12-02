#include <cuda_runtime.h>
#include "matmul.cuh"

// template: T stands for the type (int, float or double);
// the compiler makes one copy of this kernel for each type we use
template <typename T>
__global__ void matmul_kernel(const T* A, const T* B, T* C, unsigned int n){

    // 1. position inside the block; 
    unsigned int tx = threadIdx.x; 
    unsigned int ty = threadIdx.y; 

    // 2. which entry of C this thread owns
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;

    // 3. shared memory, split into the A tile and the B tile
    // extern: size comes from the 3rd launch argument (bytes)
    // unsigned char: raw bytes, because the three template copies
    // (int/float/double) must all declare this array with the same type
    extern __shared__ unsigned char smem[];

    // view the same bytes as T values; A's tile first, B's tile right after
    T* As = reinterpret_cast<T*>(smem); // target must be a pointer type, smem is a pointer
    T* Bs = As + blockDim.x * blockDim.y;

    // 4. running total for this thread's C entry
    T Csub = 0;

    // 5. how many rounds: A has n columns and B has n rows, each round
    //    covers blockDim.x of them, rounded up because n need not divide evenly
    //    num_tiles = ceil(n / blockDim.x)   (same round-up trick as blocks in HW6)

    unsigned int num_tiles = (n + blockDim.x - 1) / blockDim.x; 



    // 6. the tile loop, one round per tile, t = 0 .. num_tiles-1
    //    (a) load my one element of A's tile into As[ty*blockDim.x + tx]
    //        A element: row = my row, column = t*blockDim.x + tx
    //        load my one element of B's tile into Bs[ty*blockDim.x + tx]
    //        B element: row = t*blockDim.x + ty, column = my col
    //        if the element is outside the n x n matrix, store 0 instead
    //    __syncthreads()   whole tile is in before anyone reads it
    //    (b) for k = 0 .. blockDim.x-1:  Csub += As[ty][k] * Bs[k][tx]
    //        (1D index: As[ty*blockDim.x + k] and Bs[k*blockDim.x + tx])
    //    __syncthreads()   everyone done reading before next round overwrites

    for (unsigned int t= 0; t < num_tiles; t++){

        unsigned int a_col = t * blockDim.x + tx; 
        unsigned int b_row = t * blockDim.x + ty; 
        
        if (row < n && a_col < n){
            As[ty * blockDim.x + tx] = A[row * n + a_col];
        }
        else{
            As[ty * blockDim.x + tx] = 0; 
        }

        if (b_row < n && col < n) {
            Bs[ty * blockDim.x + tx] = B[b_row * n + col]; 
        }
        else{ 
            Bs[ty * blockDim.x + tx] = 0;
        }

        __syncthreads();

        for (unsigned int k = 0; k < blockDim.x; k++){
            Csub += As[ty * blockDim.x + k] * Bs[k*blockDim.x + tx]; 
        }

        __syncthreads(); // <- need this, before the next round overwrites As/Bs

    }


    // 7. write Csub to C[row*n + col], only if row < n and col < n

    if (row < n && col < n){
        C[row * n + col] = Csub; 
    }

}

// one launcher for all three types
template<typename T>
void matmul(const T* A, const T* B, T* C, unsigned int n, unsigned int block_dim){

    // dim3: CUDA struct with x, y, z sizes (z defaults to 1).
    // In HW06 we passed plain numbers, which CUDA treats as dim3(num, 1, 1) = 1D.
    // Here we want 2D: block_dim x block_dim threads per block,
    // seen in the kernel as blockDim.x and blockDim.y
    dim3 block(block_dim, block_dim);

    // blocks across = blocks down = ceil(n / block_dim)
    unsigned int blocks = (n + block_dim - 1) / block_dim;

    dim3 grid(blocks, blocks);

    // bytes of shared memory: two tiles of block_dim*block_dim values of T
    size_t shmem = 2 * block_dim * block_dim * sizeof(T);

    matmul_kernel<T><<<grid, block, shmem>>>(A, B, C, n);
    cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n,
                       unsigned int block_dim){
                        matmul<int>(A, B, C, n, block_dim);
                       }

__host__ void matmul_2(const float *A, const float *B, float *C, unsigned int n,
                       unsigned int block_dim){
                        matmul<float>(A, B, C, n, block_dim); 
                       }
                       
__host__ void matmul_3(const double *A, const double *B, double *C,
                       unsigned int n, unsigned int block_dim){
                        matmul<double>(A, B, C, n, block_dim); 
                       }

