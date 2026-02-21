cmake_minimum_required(VERSION 3.10)

project(opencv_project)

enable_language(CUDA)

find_package(OpenCV REQUIRED)

#add_executable(cuda_app ORB_detector.cpp)
# add_executable(cuda_dnn cuda_dnn.cpp)
# add_executable(videoDetect vidodetect.cpp image_process.cu)
add_executable(imageDetect imagedetect.cpp image_process.cu)

#target_link_libraries(cuda_app PRIVATE ${OpenCV_LIBS})
target_link_libraries(imageDetect PRIVATE ${OpenCV_LIBS})
# target_link_libraries(videoDetect PRIVATE ${OpenCV_LIBS})
# target_include_directories(cuda_app PRIVATE ${OpenCV_INCLUDE_DIRS})
target_include_directories(imageDetect PRIVATE ${OpenCV_INCLUDE_DIRS})
# target_include_directories(videoDetect PRIVATE ${OpenCV_INCLUDE_DIRS})