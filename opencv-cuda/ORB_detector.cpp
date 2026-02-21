#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/cudafeatures2d.hpp>

int main(){
    cv::Mat h_img = cv::imread("/home/raju/Downloads/Tenancy Agreement_1.jpg", cv::IMREAD_GRAYSCALE);
    if(h_img.empty()){
        std::cerr << "Could not open image!\n";
        return -1;
    }
    cv::cuda::GpuMat d_img;
    d_img.upload(h_img);

    cv::Ptr<cv::cuda::ORB> d_orb = cv::cuda::ORB::create(500, 1.2f, 8, 31, 0, 2, 0, 31, 20);
    cv::cuda::GpuMat d_descriptors;
    std::vector<cv::KeyPoint> h_keypoints;

    // OpenCV 4.5.5 CUDA ORB: detect expects host keypoints (std::vector<cv::KeyPoint>)
    d_orb->detectAndCompute(d_img, cv::noArray(), h_keypoints, d_descriptors);
    // compute accepts host keypoints as well and outputs GPU descriptors
    //d_orb->compute(d_img, h_keypoints, d_descriptors);
    cv::Mat h_descriptors;
    d_descriptors.download(h_descriptors);

    cv::Mat out_img;
    cv::drawKeypoints(h_img, h_keypoints, out_img, cv::Scalar(0,255,0));

    std::cout << "Detected " << h_keypoints.size() << " keypoints.\n";
    cv::imshow("ORB Keypoints", out_img);
    cv::waitKey(0);

    return 0;
}
