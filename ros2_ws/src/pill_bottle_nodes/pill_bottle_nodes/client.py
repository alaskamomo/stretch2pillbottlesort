# client.py: a helper node the testers and the task manager use to talk to the other nodes.
# It spins in a background thread, so callers can write plain step-by-step code.
import os
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from pill_bottle_interfaces.msg import BottleState, Detections, GripperView, Obstacles
from pill_bottle_interfaces.srv import MoveJoints, PlanGrasp

from . import topics
from .common import frame_position, image_to_numpy, lookup_matrix, update_joints, wait_future


class PillClient(Node):
    def __init__(self, name):
        super().__init__(name)
        self.joints = {}
        self.efforts = {}
        self._latest = {}
        self._events = {}
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        # light topics: subscribed now. Image topics: only when this program first asks for one (_ensure), so the
        # skill nodes and testers don't each pull every camera stream over the network.
        self._topics = {"state": (BottleState, "/pill_bottle/state"),
                        "detections": (Detections, "/pill_bottle/detections"),
                        "gripper_view": (GripperView, "/pill_bottle/gripper_view"),
                        "orientation_vision": (String, "/pill_bottle/orientation_vision"),
                        "camera_info": (CameraInfo, topics.HEAD_INFO),
                        "scan": (LaserScan, "/scan"),
                        "obstacles": (Obstacles, "/pill_bottle/obstacles"),
                        "claw_image": (Image, topics.CLAW_IMAGE),
                        "head_debug": (Image, "/pill_bottle/debug_image"),
                        "head_color": (Image, topics.HEAD_COLOR),
                        "depth": (Image, topics.HEAD_DEPTH),
                        "masks": (Image, "/pill_bottle/masks"),           # sam3_masker (laptop), on request
                        "masked_detections": (Detections, "/pill_bottle/masked_detections")}
        self._lazy = {"claw_image", "head_debug", "head_color", "depth", "masks", "masked_detections"}
        self._subscribed = set()
        self._sub_lock = threading.Lock()
        for key in self._topics:
            self._events[key] = threading.Condition()
            if key not in self._lazy:
                self._subscribe(key)
        self.move_cli = self.create_client(MoveJoints, "/pill_bottle/move_joints")
        self.plan_cli = self.create_client(PlanGrasp, "/pill_bottle/plan_grasp")
        from std_srvs.srv import Trigger
        self.sam3_cli = self.create_client(Trigger, "/pill_bottle/sam3_mask")
        self._actions = {}
        # 4 threads: an action server can block in a long goal while topics, service replies and cancel requests
        # are still handled
        self._executor = MultiThreadedExecutor(num_threads=4)
        self._executor.add_node(self)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    # ---- topics ----
    def _subscribe(self, key):
        typ, topic = self._topics[key]
        # best effort for sensors: connects whether the driver publishes reliable or best effort
        qos = topics.image_qos() if typ in (Image, CameraInfo) else (qos_profile_sensor_data if key == "scan" else 1)
        self.create_subscription(typ, topic, lambda m, k=key: self._store(k, m), qos)
        self._subscribed.add(key)

    def _ensure(self, key, wait_s=2.0):
        """Subscribe to an image topic the first time it's needed, and give the first frame a moment to arrive."""
        with self._sub_lock:
            if key in self._subscribed:
                return
            self._subscribe(key)
        end = time.time() + wait_s
        with self._events[key]:
            while key not in self._latest and time.time() < end:
                self._events[key].wait(end - time.time())

    def _on_joints(self, msg):
        update_joints(self.joints, self.efforts, msg)

    def _store(self, key, msg):
        with self._events[key]:
            self._latest[key] = (time.time(), msg)
            self._events[key].notify_all()

    def wait_for(self, key, timeout_s=5.0, newer_than=None):
        """Latest message on a topic ('state', 'detections', 'gripper_view', 'head_color', ...) received after
        `newer_than`."""
        self._ensure(key, 0.0)
        newer_than = time.time() if newer_than is None else newer_than
        end = time.time() + timeout_s
        with self._events[key]:
            while True:
                got = self._latest.get(key)
                if got and got[0] > newer_than:
                    return got[1]
                left = end - time.time()
                if left <= 0:
                    return None
                self._events[key].wait(left)

    def snapshot(self, key, path, timeout_s=2.0):
        """Save the next image on 'claw_image' or 'head_debug' to path. Returns True if saved."""
        import cv2
        msg = self.wait_for(key, timeout_s)
        if msg is None:
            return False
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return bool(cv2.imwrite(path, image_to_numpy(msg)))

    def finger(self):
        """(position rad, effort) of joint_gripper_finger_left, or (None, None)."""
        return self.joints.get("joint_gripper_finger_left"), self.efforts.get("joint_gripper_finger_left")

    # ---- services ----
    def sam3_mask(self, timeout_s=30.0):
        """Ask sam3_masker to mask the latest detection frame. -> (ok, message). Fast 'no' if it isn't running."""
        from std_srvs.srv import Trigger
        if not self.sam3_cli.wait_for_service(timeout_sec=0.5):
            return False, "sam3_masker isn't running"
        res = wait_future(self.sam3_cli.call_async(Trigger.Request()), timeout_s)
        if res is None:
            return False, f"sam3_masker took longer than {timeout_s:.0f} s"
        return res.success, res.message

    def move(self, **joints):
        """move(joint_lift=0.6, wrist_extension=0.1) -> (ok, message)"""
        if not self.move_cli.wait_for_service(timeout_sec=3.0):
            return False, "motion_node isn't running"
        req = MoveJoints.Request()
        req.names = list(joints)
        req.positions = [float(v) for v in joints.values()]
        res = wait_future(self.move_cli.call_async(req), 60.0)
        if res is None:
            return False, "move_joints timed out"
        return res.success, res.message

    def plan(self, state):
        if not self.plan_cli.wait_for_service(timeout_sec=3.0):
            return None
        req = PlanGrasp.Request()
        req.bottle = state
        return wait_future(self.plan_cli.call_async(req), 10.0)

    # ---- actions (the skill servers: look_server, grasp_server, navigator) ----
    def action(self, name, goal, timeout_s=600.0, feedback=None, raise_on_abort=False):
        """Send a goal to /pill_bottle/<name> and wait for the result. feedback(text) gets each step.
        Returns the result message, or raises RuntimeError if the server isn't running / refuses / times out
        (or, with raise_on_abort, if the server hit an error doing it)."""
        from rclpy.action import ActionClient
        from . import actions
        typ = actions.TYPES[name]
        if name not in self._actions:
            self._actions[name] = ActionClient(self, typ, f"/pill_bottle/{name}")
        cli = self._actions[name]
        if not cli.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"/pill_bottle/{name} isn't running ({actions.WHERE[name]})")
        cb = (lambda m: feedback(m.feedback.step)) if feedback else None
        handle = wait_future(cli.send_goal_async(goal, feedback_callback=cb), 10.0)
        if handle is None or not handle.accepted:
            raise RuntimeError(f"/pill_bottle/{name} refused the goal")
        self._active = handle
        try:
            res = wait_future(handle.get_result_async(), timeout_s)
        except KeyboardInterrupt:
            handle.cancel_goal_async()
            raise
        finally:
            self._active = None
        if res is None:
            handle.cancel_goal_async()
            raise RuntimeError(f"/pill_bottle/{name} took more than {timeout_s:.0f} s; canceled it")
        if raise_on_abort and res.status == 6:          # action_msgs/GoalStatus.STATUS_ABORTED
            r = res.result
            raise RuntimeError(f"/pill_bottle/{name} failed: {getattr(r, 'message', '') or getattr(r, 'why', '')}")
        return res.result

    def latest(self, key):
        """Newest message on a topic, however old, or None."""
        self._ensure(key)
        got = self._latest.get(key)
        return got[1] if got else None

    # ---- tf ----
    def position(self, frame, base="base_link"):
        return frame_position(self.tf_buffer, base, frame)

    def matrix(self, target, source, stamp=None):
        """4x4 transform from source into target (stamp = a builtin_interfaces Time, or None for the latest)."""
        from rclpy.time import Time
        if stamp is not None:
            try:
                return lookup_matrix(self.tf_buffer, target, source, Time.from_msg(stamp))
            except Exception:
                pass
        return lookup_matrix(self.tf_buffer, target, source)

    def wait_joints(self, timeout_s=5.0):
        end = time.time() + timeout_s
        while time.time() < end and "joint_lift" not in self.joints:
            time.sleep(0.1)
        return "joint_lift" in self.joints

    def close(self):
        self._executor.shutdown()
        self.destroy_node()


def start(name):
    rclpy.init()
    return PillClient(name)


def ask(question):
    """Ask before moving. Returns False on 'n' or Ctrl+D."""
    try:
        return input(f"{question} [Enter = yes, n = no] ").strip().lower() not in ("n", "no")
    except EOFError:
        return False
