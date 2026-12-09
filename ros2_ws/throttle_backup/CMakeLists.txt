cmake_minimum_required(VERSION 3.5)
project(synchronized_throttle)

# Use C++14 (ROS 2 default)
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

# --- Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(image_transport REQUIRED)
find_package(message_filters REQUIRED)

###################################
## Build
###################################

# Executable node
add_executable(${PROJECT_NAME}_node src/rgbd_synchronizer.cpp)

# Link dependencies to the executable
ament_target_dependencies(${PROJECT_NAME}_node
  rclcpp
  sensor_msgs
  image_transport
  message_filters
)

###################################
## Install
###################################

# Install the C++ executable
install(TARGETS
  ${PROJECT_NAME}_node
  DESTINATION lib/${PROJECT_NAME}
)

# (Optional) Install launch files
install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
  FILES_MATCHING PATTERN "*.launch.py"
)

###################################
## Package Export
###################################
ament_package()
