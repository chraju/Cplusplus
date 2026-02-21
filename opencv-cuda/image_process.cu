#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <opencv2/core/cuda.hpp>
#include <device_functions.h>

using namespace cv;

__global__ void adjustImageKernel(cuda::PtrStepSz<uchar3> img, float alpha, int beta){
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    if(x < img.cols && y < img.rows){
        uchar3 pixel = img(y,x);
        pixel.x = (uchar)fminf(fmaxf(alpha * pixel.x + beta, 0.0f), 255.0f);
        pixel.y = (uchar)fminf(fmaxf(alpha * pixel.y + beta, 0.0f), 255.0f);
        pixel.z = (uchar)fminf(fmaxf(alpha * pixel.z + beta, 0.0f), 255.0f);
        img(y,x) = pixel;
    }
}

void callAdjustKernel(cuda::GpuMat img, float alpha, int beta) {
    std::cout << "Launching kernel with alpha: " << alpha << " and beta: " << beta << std::endl;
    dim3 blockSize(16, 16);
    dim3 gridSize((img.cols + blockSize.x - 1) / blockSize.x, (img.rows + blockSize.y - 1) / blockSize.y);
    adjustImageKernel<<<gridSize, blockSize>>>(img, alpha, beta);

    cudaDeviceSynchronize();
}