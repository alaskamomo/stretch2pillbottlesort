// rgbd_throttle (C++, runs ON THE ROBOT): same job as Prof. Martinson's synchronized_throttle_node and our Python
// camera_throttle, in C++ so it costs the robot less CPU.
//   subscribes /camera/color/image_raw, /camera/aligned_depth_to_color/image_raw, /camera/color/camera_info
//              (paired by time stamp, approximate time)
//   publishes  /camera_throttled/color/image_raw, /camera_throttled/aligned_depth_to_color/image_raw,
//              /camera_throttled/color/camera_info   at rate_hz matched sets a second, messages passed on unchanged
// The prof's node crashed with std::bad_weak_ptr because it called shared_from_this() in its constructor. This one
// never does: message_filters gets the raw `this` pointer, and the callback is bound to `this`.
//   ros2 run pill_bottle_cpp rgbd_throttle --ros-args -p rate_hz:=2.0
#include <chrono>
#include <functional>
#include <memory>
#include <string>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;
using Policy = message_filters::sync_policies::ApproximateTime<Image, Image, CameraInfo>;

class RgbdThrottle : public rclcpp::Node
{
public:
  RgbdThrottle()
  : Node("rgbd_throttle")
  {
    rate_hz_ = declare_parameter<double>("rate_hz", 2.0);
    const auto in_ns = declare_parameter<std::string>("in_ns", "/camera");
    const auto out_ns = declare_parameter<std::string>("out_ns", "/camera_throttled");
    const auto queue = declare_parameter<int>("queue", 5);
    period_ = rate_hz_ > 0.0 ? 1.0 / rate_hz_ : 0.0;

    color_pub_ = create_publisher<Image>(out_ns + "/color/image_raw", 1);
    depth_pub_ = create_publisher<Image>(out_ns + "/aligned_depth_to_color/image_raw", 1);
    info_pub_ = create_publisher<CameraInfo>(out_ns + "/color/camera_info", 1);

    const rmw_qos_profile_t qos = rmw_qos_profile_sensor_data;
    color_sub_.subscribe(this, in_ns + "/color/image_raw", qos);
    depth_sub_.subscribe(this, in_ns + "/aligned_depth_to_color/image_raw", qos);
    info_sub_.subscribe(this, in_ns + "/color/camera_info", qos);
    sync_ = std::make_unique<message_filters::Synchronizer<Policy>>(
      Policy(static_cast<uint32_t>(queue)), color_sub_, depth_sub_, info_sub_);
    sync_->registerCallback(
      std::bind(&RgbdThrottle::on_set, this, std::placeholders::_1, std::placeholders::_2,
      std::placeholders::_3));

    report_timer_ = create_wall_timer(std::chrono::seconds(10), [this]() {
        RCLCPP_INFO(get_logger(), "%d sets in the last 10 s (%.1f/s)", sent_, sent_ / 10.0);
        sent_ = 0;
      });
    RCLCPP_INFO(
      get_logger(), "rgbd_throttle: %s/... -> %s/... at %.1f Hz", in_ns.c_str(), out_ns.c_str(), rate_hz_);
  }

private:
  void on_set(
    const Image::ConstSharedPtr & color, const Image::ConstSharedPtr & depth,
    const CameraInfo::ConstSharedPtr & info)
  {
    const double now = this->now().seconds();
    if (period_ > 0.0 && now - last_ < period_) {
      return;
    }
    last_ = now;
    color_pub_->publish(*color);
    depth_pub_->publish(*depth);
    info_pub_->publish(*info);
    ++sent_;
  }

  double rate_hz_{2.0};
  double period_{0.5};
  double last_{0.0};
  int sent_{0};
  message_filters::Subscriber<Image> color_sub_;
  message_filters::Subscriber<Image> depth_sub_;
  message_filters::Subscriber<CameraInfo> info_sub_;
  std::unique_ptr<message_filters::Synchronizer<Policy>> sync_;
  rclcpp::Publisher<Image>::SharedPtr color_pub_;
  rclcpp::Publisher<Image>::SharedPtr depth_pub_;
  rclcpp::Publisher<CameraInfo>::SharedPtr info_pub_;
  rclcpp::TimerBase::SharedPtr report_timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<RgbdThrottle>());
  rclcpp::shutdown();
  return 0;
}
