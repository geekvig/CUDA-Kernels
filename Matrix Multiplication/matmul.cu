#include <cuda_runtime.h>
#define TILE_SIZE 16
__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N,
                                             int K) {

    int tx = threadIdx.x; int ty = threadIdx.y;
    int bx = blockIdx.x;  int by = blockIdx.y;
    int row = blockDim.y * by + ty;
    int col = blockDim.x * bx + tx;

    __shared__ float A_sh[TILE_SIZE][TILE_SIZE];
    __shared__ float B_sh[TILE_SIZE][TILE_SIZE];

    float ret = 0.0f;

    for (int tile = 0; tile < (N + TILE_SIZE - 1)/ TILE_SIZE; tile++) {
        if (row < M && (tile * TILE_SIZE + tx < N)) {
            A_sh[ty][tx] = A[row * N + (tile * TILE_SIZE + tx)];
        }
        else 
            A_sh[ty][tx] = 0.0f;

        if (col < K && (TILE_SIZE * tile + ty) < N) {
            B_sh[ty][tx] = B[(TILE_SIZE * tile + ty) * K + col];
        }
        else 
            B_sh[ty][tx] = 0.0f;
        __syncthreads();

        for (int i = 0; i < TILE_SIZE; i++) {
            ret += A_sh[ty][i] * B_sh[i][tx];
        }
        __syncthreads();
    }
    if (row < M && col < K)
        C[row * K + col] = ret;
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
