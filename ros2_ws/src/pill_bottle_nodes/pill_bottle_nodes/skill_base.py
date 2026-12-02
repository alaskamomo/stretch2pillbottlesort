# skill_base.py: what the three skill nodes (look_server, grasp_server, navigator) share.
#
# A skill node offers robot abilities as ROS 2 ACTIONS: a goal goes in, step-by-step feedback comes out while it
# works, then a result. Actions (not services) because these take seconds to minutes and can be canceled.
# The mission, task_manager and testers are action CLIENTS: they decide what to do, the skill nodes do it.
#
# Inside, a skill node uses the same tested code as before: task_manager.TaskManager for moves (through
# motion_node), verify and label reading, and world_robot.RosIO for the head camera + depth, lidar and base moves.
# One goal runs at a time per node (the robot has one arm and one base). Every move checks for a cancel first.
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup


class Canceled(RuntimeError):
    pass


def _set(msg, field, value):
    if hasattr(msg, field):
        setattr(msg, field, value)


class SkillServer:
    def __init__(self, name, extra=None):
        from .task_manager import TaskManager
        from .world_robot import ROBOT_WORLD_SETTINGS, RosIO
        # skill nodes never ask questions on a terminal: the client decides whether to go ahead
        self.tm = TaskManager({"confirm": False, "yes": True, "dry_run": False}, name)
        self.node = self.tm.c
        for k, v in dict(ROBOT_WORLD_SETTINGS, **(extra or {})).items():
            if k not in self.tm.p:
                self.node.declare_parameter(k, v)
                self.tm.p[k] = self.node.get_parameter(k).value
        self.io = RosIO(self.tm, self.tm.p)
        self.lock = threading.Lock()
        self.goal = None
        self.goal_type = None
        self.group = ReentrantCallbackGroup()
        self._servers = []
        real_move = self.tm.move

        def move(*label, **joints):
            self._check_cancel()
            return real_move(*label, **joints)

        self.tm.move = move            # RosIO, grasp.py and label_steps all move through tm.move
        self.tm.say = self.say

    # ---- feedback / cancel ----
    def say(self, text):
        self.node.get_logger().info(text)
        g = self.goal
        if g is not None:
            fb = self.goal_type.Feedback()
            fb.step = str(text)
            try:
                g.publish_feedback(fb)
            except Exception:
                pass

    def _check_cancel(self):
        g = self.goal
        if g is not None and g.is_cancel_requested:
            raise Canceled("canceled (stopped at your request)")   # label_steps re-raises on this text

    def refresh(self):
        """Pick up `ros2 param set /<node> ...` changes before each goal."""
        for k in list(self.tm.p):
            try:
                self.tm.p[k] = self.node.get_parameter(k).value
            except Exception:
                pass
        self.io.s.update({k: v for k, v in self.tm.p.items() if k in self.io.s})

    # ---- serving ----
    def serve(self, name, typ, fn):
        """Offer fn(goal_request) -> result message as the action /pill_bottle/<name>."""
        def execute(goal_handle):
            with self.lock:
                self.goal, self.goal_type = goal_handle, typ
                self.refresh()
                t0 = time.time()
                try:
                    result = fn(goal_handle.request)
                    if goal_handle.is_cancel_requested:
                        goal_handle.canceled()
                    else:
                        goal_handle.succeed()
                    self.node.get_logger().info(f"{name}: done in {time.time() - t0:.1f} s")
                    return result
                except Canceled:
                    goal_handle.canceled()
                    r = typ.Result()
                    _set(r, "status", "canceled")
                    _set(r, "why", "canceled")
                    self.node.get_logger().warn(f"{name}: canceled")
                    return r
                except Exception as e:
                    self.node.get_logger().error(f"{name}: {e}")
                    goal_handle.abort()
                    r = typ.Result()
                    _set(r, "status", "error")
                    _set(r, "why", str(e))
                    _set(r, "message", str(e))
                    return r
                finally:
                    self.goal = None

        self._servers.append(ActionServer(self.node, typ, f"/pill_bottle/{name}", execute_callback=execute,
                                          goal_callback=lambda _g: GoalResponse.ACCEPT,
                                          cancel_callback=lambda _g: CancelResponse.ACCEPT,
                                          callback_group=self.group))
        self.node.get_logger().info(f"serving /pill_bottle/{name}")

    def spin(self):
        """The node already spins in a background thread (client.PillClient); just stay alive."""
        try:
            while rclpy.ok():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.tm.c.close()
            rclpy.try_shutdown()
