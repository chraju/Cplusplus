#include <iostream>
#include <opencv2/opencv.hpp>

using namespace cv;
using namespace std;

int main() {
    string videoPath = "/home/raju/workspace/opencv/src/Resources/test_video.mp4";
    VideoCapture cap(videoPath);
    Mat img;
    while (true) {
        cap >> img;
        if (img.empty()) {
            break;
        }
        Mat gray, canny, blur, dilated, eroded;
        cvtColor(img, gray, COLOR_BGR2GRAY);
        GaussianBlur(img, blur, Size(5, 5), 0, 0);
        Canny(img, canny, 50, 150);
        imshow("Original Video", img);
        imshow("Canny Edges", canny);
        waitKey(10);
        if (waitKey(1) == 27) break;  // Exit on ESC key
    }
    return 0;
}