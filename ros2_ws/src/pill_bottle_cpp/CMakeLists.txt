cmake_minimum_required(VERSION 3.8)
project(pill_bottle_cpp)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(message_filters REQUIRED)

add_executable(rgbd_throttle src/rgbd_throttle.cpp)
ament_target_dependencies(rgbd_throttle rclcpp sensor_msgs message_filters)
install(TARGETS rgbd_throttle DESTINATION lib/${PROJECT_NAME})

ament_package()
