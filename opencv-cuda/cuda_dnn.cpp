#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/dnn/all_layers.hpp>

using namespace cv::dnn;

void printLayerShapes(Net& net){
    std::vector<std::string> layerNames = net.getLayerNames();
    for(auto& name: layerNames){
        std::vector<MatShape> inLayerShapes;
        std::vector<MatShape> outLayerShapes;
 
        int id = net.getLayerId(name);
        MatShape inputShape = {1, 3, 300, 300}; // Example input shape (batch size, channels, height, width)
        net.getLayerShapes(inputShape, id, inLayerShapes, outLayerShapes);
        std::cout << "Layer: " << name << "\n";
        for(const auto& shape: outLayerShapes){
            std::cout << "Output Shape: [";
            for(size_t i = 0; i < shape.size(); ++i){
                std::cout << shape[i] << (i == shape.size() - 1 ? "" : ", ");
            }
            std::cout << "]\n";
        }
    }
}

void inspectLayers(Net& net) {
    std::vector<std::string> layerNames = net.getLayerNames();
    std::cout << "DNN Model Layers:\n";
    for (auto& name: layerNames) {
        int id = net.getLayerId(name);
        cv::Ptr<Layer> layer = net.getLayer(id);
        std::cout << "ID: " << id << ", Type: " << layer->type << ", Name: " << name << std::endl;
    }
}
int main(){
    std::string input = "/home/raju/workspace/opencv/src/bird.jpg";
    Net net = readNetFromCaffe("/home/raju/workspace/opencv/src/caffe/detect.prototxt", "/home/raju/workspace/opencv/src/caffe/detect.caffemodel");
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(DNN_TARGET_CUDA_FP16);
    if(net.empty()){
        std::cerr << "Error: Could not load DNN model!\n";
        return -1;
    }
    inspectLayers(net);
    printLayerShapes(net);
    std::cout << "DNN model loaded and set to use CUDA backend.\n";
    cv::namedWindow("Detections", cv::WINDOW_NORMAL);
    cv::resizeWindow("Detections", 1280, 720);

//    while(true)
    {
        cv::Mat img = cv::imread(input);
        cv::Mat inputBlob = blobFromImage(img, 0.25, cv::Size(224, 224), cv::Scalar(104, 177, 123), false);
        net.setInput(inputBlob);
        cv::Mat detections = net.forward();
        
        cv::Mat detectionMat(detections.size[2], detections.size[3], CV_32F, detections.ptr<float>());
        
        float confidenceThreshold = 0.8;
        for(int i = 0; i < detectionMat.rows; i++){
            float confidence = detectionMat.at<float>(i,2);
            if(confidence > confidenceThreshold){
                int xLeftBottom = static_cast<int>(detectionMat.at<float>(i,3) * img.cols);
                int yLeftBottom = static_cast<int>(detectionMat.at<float>(i,4) * img.rows);
                int xRightTop = static_cast<int>(detectionMat.at<float>(i,5) * img.cols);
                int yRightTop = static_cast<int>(detectionMat.at<float>(i,6) * img.rows);
                cv::Rect object(xLeftBottom, yLeftBottom, xRightTop - xLeftBottom, yRightTop - yLeftBottom);
                cv::rectangle(img, object, cv::Scalar(0, 255, 0), 2);
                std::cout << "Detection: confidence=" << confidence << ", xLeftBottom=" << xLeftBottom << ", yLeftBottom=" << yLeftBottom << ", xRightTop=" << xRightTop << ", yRightTop=" << yRightTop << std::endl;

                std::string label = cv::format("Confidence: %.2f", confidence);
                int baseLine = 0;
                cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
                cv::rectangle(img, cv::Point(xLeftBottom, yLeftBottom - labelSize.height),
                        cv::Point(xLeftBottom + labelSize.width, yLeftBottom + baseLine), cv::Scalar(255, 255, 255), cv::FILLED);
                cv::putText(img, label, cv::Point(xLeftBottom, yLeftBottom), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));   
            }
        }
        cv::imshow("Detections", img);
    }
    cv::waitKey(0);
}