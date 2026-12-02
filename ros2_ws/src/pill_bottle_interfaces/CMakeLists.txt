cmake_minimum_required(VERSION 3.8)
project(pill_bottle_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Detection.msg"
  "msg/Detections.msg"
  "msg/BottleState.msg"
  "msg/GripperView.msg"
  "msg/Circle.msg"
  "msg/Obstacles.msg"
  "msg/SeenObject.msg"
  "srv/PlanGrasp.srv"
  "srv/MoveJoints.srv"
  "srv/ReadLabelImage.srv"
  "action/Look.action"
  "action/CountBin.action"
  "action/PickBottle.action"
  "action/DropInBin.action"
  "action/DriveTo.action"
  "action/MoveBase.action"
  DEPENDENCIES std_msgs geometry_msgs sensor_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
