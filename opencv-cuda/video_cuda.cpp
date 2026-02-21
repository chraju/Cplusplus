#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <iostream>

int main(){
	//1.Open Video Stream (0=webcam, or use "path/to/video.mp4")
	cv::VideoCapture cap(0);
	if(!cap.isOpened()){
		std::cerr << "Error: could not open video stream\n";
		return -1;
	}
	cv::Mat frame;
	cv::cuda::GpuMat d_frame, d_gray;
	std::cout << "press 'q' to quit. Processing on MX150...\n";

	while(true){
		cap >> frame;
		if(frame.empty()) break;
	
		//2.Process on GPU
		d_frame.upload(frame);
		cv::cuda::cvtColor(d_frame, d_gray, cv::COLOR_BGR2GRAY);

		//3.Download result
		cv::Mat result;
		d_gray.download(result);

		//4. Display
		cv::imshow("Original", frame);
		cv::imshow("CUDA gray", result);

		if(cv::waitKey(1) == 'q') break;
	}
	cap.release();
	cv::destroyAllWindows();

	return 0;
}
