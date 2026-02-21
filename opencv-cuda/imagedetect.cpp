#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaimgproc.hpp>

using namespace cv;
using namespace std;

void callAdjustKernel(cuda::GpuMat img, float alpha, int beta);

int main() {
    string imagePath = "/home/raju/workspace/opencv/src/Resources/test.png";
    Mat img = imread(imagePath);
    cuda::HostMem h_pinned_src(Size(img.cols, img.rows), CV_8UC3);
    cuda::HostMem h_pinned_dst(Size(img.cols, img.rows), CV_8UC3);
    img.copyTo(h_pinned_src.createMatHeader());
    cuda::GpuMat gpuImg(h_pinned_src.size(), CV_8UC3);
    gpuImg.upload(h_pinned_src);

    // for(int i = 0; i < 10; i++){
    //     callAdjustKernel(gpuImg, 1.5f, 20);
    //     cuda::bilateralFilter(gpuImg, gpuImg, 5, 1, 1);
    // }
    callAdjustKernel(gpuImg, 1.5f, 20);

    //Mat h_result;
    gpuImg.download(h_pinned_dst);
    //h_result = h_pinned_dst.getMat();
    resize(h_pinned_dst.createMatHeader(), h_pinned_dst.createMatHeader(), Size(h_pinned_dst.cols/2, h_pinned_dst.rows/2), 0.5, 0.5);

    imshow("Adjusted Image", h_pinned_dst.createMatHeader());
    waitKey(0);

    return 0;

    Mat gray, canny, blur, dilated, eroded;
    cvtColor(img, gray, COLOR_BGR2GRAY);
    GaussianBlur(img, blur, Size(5, 5), 0, 0);
    Canny(img, canny, 50, 150);
    Mat kernel = getStructuringElement(MORPH_RECT, Size(5, 5));
    dilate(canny, dilated, kernel);
    erode(dilated, eroded, kernel);
    if (img.empty()) {
        cerr << "Error: Could not load image at " << imagePath << endl;
        return -1;
    }
    cout << "Image loaded successfully: " << imagePath << endl;
    cout << "Image dimensions: " << img.cols << "x" << img.rows << endl;
    imshow("Original Image", img);
    imshow("Grayscale Image", gray);
    imshow("Canny Edges", canny);
    imshow("Gaussian Blur", blur);
    imshow("Dilated Edges", dilated);
    imshow("Eroded Edges", eroded);
    waitKey(0);
    return 0;
}