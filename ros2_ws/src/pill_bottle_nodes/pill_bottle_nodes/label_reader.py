# label_reader node (perception, runs on the LAPTOP): reads one label picture with Gemini (needs the laptop's
# internet + GEMINI_API_KEY), EasyOCR as the fallback.
#   service /pill_bottle/read_label_image  ReadLabelImage: image -> label_reading result as JSON
# grasp_server does the moving (wrist turns, lift, regrasp, label_steps.py) and sends each prepared view here.
#   ros2 run pill_bottle_nodes label_reader
import json

import rclpy
from rclpy.node import Node

from pill_bottle_interfaces.srv import ReadLabelImage

from . import label_reading as lr
from .common import image_to_numpy, numpy_to_image, wait_future

SERVICE = "/pill_bottle/read_label_image"


class LabelReaderNode(Node):
    def __init__(self):
        super().__init__("label_reader")
        s = {k: self.declare_parameter(k, v).value for k, v in lr.LABEL_SETTINGS.items()}
        self.reader = lr.build_reader(s, self.get_logger().info)
        self.create_service(ReadLabelImage, SERVICE, self.read)
        self.get_logger().info(f"label_reader ready on {SERVICE}")

    def read(self, req, res):
        try:
            out = self.reader.read(image_to_numpy(req.image))
        except Exception as e:
            out = dict(lr.empty_read(), _errors=[str(e)])
        res.result_json = json.dumps(out, default=str)
        self.get_logger().info(f"read: {out.get('drug_name')} {out.get('strength')} ({out.get('_source', '?')})")
        return res


class RemoteReader:
    """Same .read(img) as label_reading.FallbackReader, but asks the label_reader node. Used by grasp_server."""
    name = "label_reader"

    def __init__(self, node, timeout_s=60.0):
        self.node, self.timeout_s = node, timeout_s
        self.cli = node.create_client(ReadLabelImage, SERVICE)

    def read(self, img_bgr):
        if not self.cli.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f"{SERVICE} isn't running (start label_reader on the laptop: laptop.launch.py "
                               "stage:=full or stage:=label)")
        req = ReadLabelImage.Request()
        req.image = numpy_to_image(img_bgr, self.node.get_clock().now().to_msg(), "label")
        res = wait_future(self.cli.call_async(req), self.timeout_s)
        if res is None:
            raise RuntimeError("label_reader took too long")
        return lr.normalize_read(json.loads(res.result_json))       # keeps _source / _errors


def main():
    rclpy.init()
    node = LabelReaderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
