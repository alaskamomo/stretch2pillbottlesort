// Backup build of synchronized_throttle's rgbd_synchronizer for ROS 2 Humble. Same topics and same job.
// Differences from the stock version:
//   - image publishers made with image_transport::create_publisher(this, ...) (no shared_from_this() in the
//     constructor)
//   - ApproximateTime sync (slop_s, default 0.05 s) instead of exact-time TimeSynchronizer
//   - rate set by the rate_hz parameter (default 2) instead of usleep() in the callback
#include <rclcpp/rclcpp.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <image_transport/image_transport.hpp>

using namespace sensor_msgs::msg;
using namespace message_filters;
using SyncPolicy = sync_policies::ApproximateTime<Image, Image>;

class RGBDSynchronizer : public rclcpp::Node
{
public:
  RGBDSynchronizer()
  : Node("rgbd_synchronizer")
  {
    rate_hz_ = this->declare_parameter<double>("rate_hz", 2.0);
    const double slop_s = this->declare_parameter<double>("slop_s", 0.05);

    // Init camera info
    color_info_msg_.height = 0;
    color_info_msg_.width = 0;
    depth_info_msg_.height = 0;
    depth_info_msg_.width = 0;

    // Publishers
    color_pub_ = image_transport::create_publisher(this, "/camera_throttled/color/image_raw");
    depth_pub_ = image_transport::create_publisher(this, "/camera_throttled/depth/image_rect_raw");

    color_info_pub_ = this->create_publisher<CameraInfo>(
        "/camera_throttled/color/camera_info", 10);
    depth_info_pub_ = this->create_publisher<CameraInfo>(
        "/camera_throttled/depth/camera_info", 10);

    // One-shot subscriptions for camera info
    cinfo_sub_ = this->create_subscription<CameraInfo>(
        "/camera/color/camera_info", 1,
        std::bind(&RGBDSynchronizer::color_info_callback, this, std::placeholders::_1));

    dinfo_sub_ = this->create_subscription<CameraInfo>(
        "/camera/depth/camera_info", 1,
        std::bind(&RGBDSynchronizer::depth_info_callback, this, std::placeholders::_1));

    // Message filters for sync
    color_image_sub_.subscribe(this, "/camera/color/image_raw");
    depth_image_sub_.subscribe(this, "/camera/depth/image_rect_raw");

    SyncPolicy policy(10);
    policy.setMaxIntervalDuration(rclcpp::Duration::from_seconds(slop_s));
    sync_ = std::make_shared<Synchronizer<SyncPolicy>>(policy, color_image_sub_, depth_image_sub_);
    sync_->registerCallback(
        std::bind(&RGBDSynchronizer::callback, this,
                  std::placeholders::_1, std::placeholders::_2));
    RCLCPP_INFO(this->get_logger(), "rgbd_synchronizer: %.1f sets/s, slop %.3f s", rate_hz_, slop_s);
  }

private:
  // Publishers
  image_transport::Publisher color_pub_;
  image_transport::Publisher depth_pub_;
  rclcpp::Publisher<CameraInfo>::SharedPtr color_info_pub_;
  rclcpp::Publisher<CameraInfo>::SharedPtr depth_info_pub_;

  // Camera info msgs
  CameraInfo color_info_msg_, depth_info_msg_;

  // One-shot subs
  rclcpp::Subscription<CameraInfo>::SharedPtr cinfo_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr dinfo_sub_;

  // Message filters
  message_filters::Subscriber<Image> color_image_sub_;
  message_filters::Subscriber<Image> depth_image_sub_;
  std::shared_ptr<Synchronizer<SyncPolicy>> sync_;

  double rate_hz_{2.0};
  rclcpp::Time last_sent_{0, 0, RCL_ROS_TIME};

  void color_info_callback(const CameraInfo::SharedPtr cam_info)
  {
    RCLCPP_INFO(this->get_logger(), "Received color info message");
    color_info_msg_ = *cam_info;
    cinfo_sub_.reset();  // unsubscribes
  }

  void depth_info_callback(const CameraInfo::SharedPtr cam_info)
  {
    RCLCPP_INFO(this->get_logger(), "Received depth info message");
    depth_info_msg_ = *cam_info;
    dinfo_sub_.reset();  // unsubscribes
  }

  void callback(const Image::ConstSharedPtr &color_image,
                const Image::ConstSharedPtr &depth_image)
  {
   : skip sets instead of usleep()
    const rclcpp::Time now = this->now();
    if (rate_hz_ > 0.0 && last_sent_.nanoseconds() > 0 &&
        (now - last_sent_).seconds() < 1.0 / rate_hz_) {
      return;
    }
    last_sent_ = now;
    color_pub_.publish(color_image);
    depth_pub_.publish(depth_image);

    color_info_msg_.header = color_image->header;
    depth_info_msg_.header = depth_image->header;

    color_info_pub_->publish(color_info_msg_);
    depth_info_pub_->publish(depth_info_msg_);
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<RGBDSynchronizer>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
