#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>

int main(){
	try{
	//1. Check if CUDA is accessible
	int device_count = cv::cuda::getCudaEnabledDeviceCount();
	if(device_count <= 0){
		std::cerr << "Error: no CUDA devices found!" << std::endl;
		return -1;
	}
	for(int i = 0; i < device_count; i++){
		cv::cuda::printShortCudaDeviceInfo(i);

		cv::cuda::DeviceInfo devInfo(i);
		std::cout << "\n--- Detailed Device Info ---" << std::endl;
		std::cout << "Name:		" << devInfo.name() << std::endl;
		std::cout << "Compute Copability: " << devInfo.majorVersion() << std::endl;
		std::cout << "Total Memory:	" << devInfo.totalMemory() << std::endl;
		std::cout << "Multi-Processors: " << devInfo.multiProcessorCount() << std::endl;
		if(devInfo.isCompatible()){
			std::cout << "Status:		Compatible with your OpenCV build" << std::endl;
		} else {
			std::cout << "Status:		Not compatible" << std::endl;
		}
	}
	} catch(const cv::Exception& e){
		std::cerr << "OpenCV Error:" << e.what() << std::endl;
	}

	return 0;
}
