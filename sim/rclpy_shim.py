"""
Minimal stand-in for rclpy and the message packages used by mpc_node.py, so the
real node file can run inside a plain-Python simulation (no ROS installation).

Only what mpc_node.py touches is implemented: Node (parameters, logger, clock,
publishers, subscriptions, timers) and the message classes Pose, PoseStamped,
Twist, JointState, Float64MultiArray, Time.

Usage:
    import rclpy_shim; rclpy_shim.install()     # before importing mpc_node
    bus = rclpy_shim.BUS                         # topic bus + simulated clock
"""
import sys
import types


# ----------------------------------------------------------------- messages
class Time:
    def __init__(self, sec=0, nanosec=0):
        self.sec = int(sec)
        self.nanosec = int(nanosec)


class Header:
    def __init__(self):
        self.stamp = Time()
        self.frame_id = ""


class Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


Point = Vector3


class Quaternion:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        self.x, self.y, self.z, self.w = x, y, z, w


class Pose:
    def __init__(self):
        self.position = Point()
        self.orientation = Quaternion()


class PoseStamped:
    def __init__(self):
        self.header = Header()
        self.pose = Pose()


class Twist:
    def __init__(self):
        self.linear = Vector3()
        self.angular = Vector3()


class JointState:
    def __init__(self):
        self.header = Header()
        self.name = []
        self.position = []
        self.velocity = []
        self.effort = []


class Float64MultiArray:
    def __init__(self):
        self.data = []


# ----------------------------------------------------------------- clock / bus
def sec_to_time(t):
    s = int(t)
    return Time(s, int(round((t - s) * 1e9)) % 1000000000)


class Duration:
    def __init__(self, nanoseconds):
        self.nanoseconds = int(nanoseconds)


class ClockTime:
    def __init__(self, ns):
        self.nanoseconds = int(ns)

    def __sub__(self, other):
        return Duration(self.nanoseconds - other.nanoseconds)

    def to_msg(self):
        return sec_to_time(self.nanoseconds * 1e-9)


class Bus:
    """Topic bus with a simulated clock. Messages are delivered immediately unless
    a per-topic delay is set (delivered by deliver_due())."""

    def __init__(self):
        self.t = 0.0
        self.subs = {}      # topic -> [callback]
        self.timers = []    # [period, callback, next_time]
        self.delay = {}     # topic -> seconds
        self.queue = []     # (deliver_time, topic, msg)
        self.taps = {}      # topic -> [callback] (harness listeners, no delay)
        self.log = []

    def reset(self):
        self.__init__()

    def publish(self, topic, msg):
        for cb in self.taps.get(topic, []):
            cb(msg)
        d = self.delay.get(topic, 0.0)
        if d <= 0.0:
            for cb in self.subs.get(topic, []):
                cb(msg)
        else:
            self.queue.append((self.t + d, topic, msg))

    def deliver_due(self):
        if not self.queue:
            return
        due = [q for q in self.queue if q[0] <= self.t + 1e-12]
        self.queue = [q for q in self.queue if q[0] > self.t + 1e-12]
        for _, topic, msg in sorted(due, key=lambda q: q[0]):
            for cb in self.subs.get(topic, []):
                cb(msg)

    def run_timers(self):
        for tm in self.timers:
            if self.t + 1e-12 >= tm[2]:
                tm[2] += tm[0]
                tm[1]()


BUS = Bus()


# ----------------------------------------------------------------- rclpy API
class _ParamValue:
    def __init__(self, v):
        self.string_value = v if isinstance(v, str) else ""
        self.double_value = float(v) if isinstance(v, (int, float)) else 0.0
        self.integer_value = int(v) if isinstance(v, (int, float)) else 0
        self.bool_value = bool(v)


class _Param:
    def __init__(self, v):
        self._v = v
        self.value = v

    def get_parameter_value(self):
        return _ParamValue(self._v)


class _Logger:
    def __init__(self, name):
        self.name = name

    def _w(self, lvl, msg):
        BUS.log.append((round(BUS.t, 4), lvl, str(msg)))

    def info(self, m): self._w("INFO", m)
    def warn(self, m): self._w("WARN", m)
    warning = warn
    def error(self, m): self._w("ERROR", m)
    def debug(self, m): pass


class _Clock:
    def now(self):
        return ClockTime(round(BUS.t * 1e9))


class _Publisher:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, msg):
        BUS.publish(self.topic, msg)


class Node:
    PARAM_OVERRIDES = {}

    def __init__(self, name):
        self._name = name
        self._params = {}
        self._logger = _Logger(name)
        self._clock = _Clock()

    def declare_parameter(self, name, default=None):
        self._params[name] = Node.PARAM_OVERRIDES.get(name, default)

    def get_parameter(self, name):
        return _Param(self._params.get(name))

    def get_logger(self):
        return self._logger

    def get_clock(self):
        return self._clock

    def create_subscription(self, msg_type, topic, cb, qos):
        BUS.subs.setdefault(topic, []).append(cb)
        return object()

    def create_publisher(self, msg_type, topic, qos):
        return _Publisher(topic)

    def create_timer(self, period, cb):
        BUS.timers.append([float(period), cb, BUS.t + float(period)])
        return object()

    def destroy_node(self):
        pass


def install():
    """Register fake rclpy / message modules in sys.modules."""
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    rclpy = mod("rclpy", init=lambda args=None: None, shutdown=lambda: None,
                spin=lambda node: None, get_default_context=lambda: types.SimpleNamespace(on_shutdown=lambda f: None))
    rclpy.node = mod("rclpy.node", Node=Node)
    mod("geometry_msgs")
    mod("geometry_msgs.msg", Pose=Pose, PoseStamped=PoseStamped, Twist=Twist,
        Point=Point, Quaternion=Quaternion, Vector3=Vector3)
    mod("builtin_interfaces")
    mod("builtin_interfaces.msg", Time=Time)
    mod("sensor_msgs")
    mod("sensor_msgs.msg", JointState=JointState)
    mod("std_msgs")
    mod("std_msgs.msg", Float64MultiArray=Float64MultiArray, Header=Header)
