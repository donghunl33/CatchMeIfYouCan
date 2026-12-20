"""
MuJoCo scene of the catching setup, built as an XML string.

Real setup (project site / repo):
  - Kinova Gen3 (7-DoF) on a table, robot base frame = world frame
  - Velcro pad, 15 cm diameter, on a mount at the tool tip; Kortex reports the tool tip
    ~0.12 m in front of end_effector_link (= MuJoCo pinch_site)
  - Velcro ball, 6 cm diameter
  - Catapult ~2.7-3 m in front of the robot (+x), ball crosses the catch plane x = 0.576 m
  - Indoors: no wind, no air drag (MuJoCo default: density = viscosity = 0)

Robot meshes come from google-deepmind/mujoco_menagerie (kinova_gen3/assets);
pass its path with menagerie_dir or set MENAGERIE_DIR (sim/get_menagerie.sh fetches it).

Contact groups:
  robot   contype=2 conaffinity=0   (no robot-robot / robot-table contacts)
  static  contype=4 conaffinity=0   (table, floor)
  ball    contype=1 conaffinity=6   (touches robot, pad and static geometry)
"""
import os

BALL_RADIUS = 0.03        # 6 cm diameter
BALL_MASS = 0.035         # [kg] (not given; typical Velcro ball)
PAD_RADIUS = 0.075        # 15 cm diameter
PAD_THICK = 0.008         # [m]
TOOL_TIP = 0.12           # [m] from end_effector_link (pinch_site) along its z axis
PLANE_X = 0.576
TABLE_TOP_Z = 0.0         # robot base sits on the table top


def find_menagerie(menagerie_dir=None):
    cands = [menagerie_dir, os.environ.get("MENAGERIE_DIR"),
             os.path.expanduser("~/mujoco_menagerie"),
             os.path.join(os.path.dirname(os.path.abspath(__file__)), "mujoco_menagerie")]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "kinova_gen3", "assets", "base_link.stl")):
            return os.path.join(c, "kinova_gen3", "assets")
    raise FileNotFoundError(
        "Kinova Gen3 meshes not found. Run sim/get_menagerie.sh, or set MENAGERIE_DIR "
        "to a clone of https://github.com/google-deepmind/mujoco_menagerie")


def build_xml(menagerie_dir=None, show_plane=True):
    meshdir = find_menagerie(menagerie_dir)
    plane_vis = f"""
    <geom name="catch_plane" type="box" pos="{PLANE_X} 0 0.55" size="0.001 0.65 0.45"
          rgba="0.3 0.7 1.0 0.08" contype="0" conaffinity="0" group="1"/>""" if show_plane else ""
    return f"""
<mujoco model="catch_me_if_you_can">
  <compiler angle="radian" meshdir="{meshdir}"/>
  <option timestep="0.001" integrator="implicitfast" gravity="0 0 -9.81" density="0" viscosity="0"/>

  <default>
    <default class="visual">
      <geom type="mesh" contype="0" conaffinity="0" group="2" rgba="0.75 0.75 0.78 1"/>
    </default>
    <default class="collision">
      <geom type="mesh" group="3" contype="2" conaffinity="0"/>
    </default>
    <default class="static">
      <geom contype="4" conaffinity="0" group="0"/>
    </default>
    <default class="deco">
      <geom contype="0" conaffinity="0" group="1"/>
    </default>
  </default>

  <asset>
    <mesh name="base_link" file="base_link.stl"/>
    <mesh name="shoulder_link" file="shoulder_link.stl"/>
    <mesh name="half_arm_1_link" file="half_arm_1_link.stl"/>
    <mesh name="half_arm_2_link" file="half_arm_2_link.stl"/>
    <mesh name="forearm_link" file="forearm_link.stl"/>
    <mesh name="spherical_wrist_1_link" file="spherical_wrist_1_link.stl"/>
    <mesh name="spherical_wrist_2_link" file="spherical_wrist_2_link.stl"/>
    <mesh name="bracelet_with_vision_link" file="bracelet_with_vision_link.stl"/>
    <texture type="skybox" builtin="gradient" rgb1="0.92 0.93 0.95" rgb2="0.75 0.77 0.8" width="256" height="1536"/>
    <texture type="2d" name="floor" builtin="checker" rgb1="0.62 0.62 0.6" rgb2="0.56 0.56 0.54" width="300" height="300"/>
    <material name="floor" texture="floor" texuniform="true" texrepeat="4 4" reflectance="0.05"/>
    <material name="table" rgba="0.55 0.42 0.3 1"/>
    <material name="velcro_pad" rgba="0.12 0.12 0.14 1"/>
    <material name="velcro_ball" rgba="0.98 0.78 0.1 1"/>
  </asset>

  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="1920" offheight="1080" azimuth="135" elevation="-18"/>
    <quality shadowsize="4096"/>
  </visual>

  <worldbody>
    <light pos="1.2 0 3" dir="0 0 -1" directional="true" castshadow="false" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" class="static" type="plane" pos="0 0 -0.76" size="6 6 0.05" material="floor"/>

    <!-- robot table -->
    <geom name="robot_table" class="static" type="box" pos="-0.05 0 -0.38" size="0.45 0.6 0.38" material="table"/>
    <!-- catapult desk (visual only) -->
    <geom name="catapult_desk" class="deco" type="box" pos="3.2 -0.15 -0.33" size="0.4 0.6 0.43" material="table"/>
    {plane_vis}

    <!-- cameras for rendering -->
    <camera name="side" pos="1.45 -3.1 0.75" xyaxes="1 0 0 0 0.12 0.993" fovy="50"/>
    <camera name="front" pos="2.4 0.0 1.0" xyaxes="0 1 0 -0.35 0 0.94"/>
    <camera name="overview" pos="-0.9 -1.6 1.4" xyaxes="0.87 -0.49 0 0.25 0.45 0.86"/>
    <camera name="closeup" pos="1.0 -1.1 0.75" xyaxes="0.74 0.67 0 -0.12 0.13 0.98" fovy="45"/>

    <!-- Kinova Gen3 (from mujoco_menagerie, as in src/kinova_rl) -->
    <body name="base_link" pos="0 0 {TABLE_TOP_Z}">
      <geom class="visual" mesh="base_link"/>
      <geom class="collision" mesh="base_link"/>
      <body name="shoulder_link" pos="0 0 0.15643" quat="0 1 0 0">
        <inertial pos="-2.3e-05 -0.010364 -0.07336" quat="0.707051 0.0451246 -0.0453544 0.704263" mass="1.3773" diaginertia="0.00488868 0.00457 0.00135132"/>
        <joint name="joint_1"/>
        <geom class="visual" mesh="shoulder_link"/>
        <geom class="collision" mesh="shoulder_link"/>
        <body name="half_arm_1_link" pos="0 0.005375 -0.12838" quat="1 1 0 0">
          <inertial pos="-4.4e-05 -0.09958 -0.013278" quat="0.482348 0.516286 -0.516862 0.483366" mass="1.1636" diaginertia="0.0113017 0.011088 0.00102532"/>
          <joint name="joint_2" range="-2.24 2.24"/>
          <geom class="visual" mesh="half_arm_1_link"/>
          <geom class="collision" mesh="half_arm_1_link"/>
          <body name="half_arm_2_link" pos="0 -0.21038 -0.006375" quat="1 -1 0 0">
            <inertial pos="-4.4e-05 -0.006641 -0.117892" quat="0.706144 0.0213722 -0.0209128 0.707437" mass="1.1636" diaginertia="0.0111633 0.010932 0.00100671"/>
            <joint name="joint_3"/>
            <geom class="visual" mesh="half_arm_2_link"/>
            <geom class="collision" mesh="half_arm_2_link"/>
            <body name="forearm_link" pos="0 0.006375 -0.21038" quat="1 1 0 0">
              <inertial pos="-1.8e-05 -0.075478 -0.015006" quat="0.483678 0.515961 -0.515859 0.483455" mass="0.9302" diaginertia="0.00834839 0.008147 0.000598606"/>
              <joint name="joint_4" range="-2.57 2.57"/>
              <geom class="visual" mesh="forearm_link"/>
              <geom class="collision" mesh="forearm_link"/>
              <body name="spherical_wrist_1_link" pos="0 -0.20843 -0.006375" quat="1 -1 0 0">
                <inertial pos="1e-06 -0.009432 -0.063883" quat="0.703558 0.0707492 -0.0707492 0.703558" mass="0.6781" diaginertia="0.00165901 0.001596 0.000346988"/>
                <joint name="joint_5"/>
                <geom class="visual" mesh="spherical_wrist_1_link"/>
                <geom class="collision" mesh="spherical_wrist_1_link"/>
                <body name="spherical_wrist_2_link" pos="0 0.00017505 -0.10593" quat="1 1 0 0">
                  <inertial pos="1e-06 -0.045483 -0.00965" quat="0.44426 0.550121 -0.550121 0.44426" mass="0.6781" diaginertia="0.00170087 0.001641 0.00035013"/>
                  <joint name="joint_6" range="-2.09 2.09"/>
                  <geom class="visual" mesh="spherical_wrist_2_link"/>
                  <geom class="collision" mesh="spherical_wrist_2_link"/>
                  <body name="bracelet_link" pos="0 -0.10593 -0.00017505" quat="1 -1 0 0">
                    <inertial pos="0.000281 0.011402 -0.029798" quat="0.394358 0.596779 -0.577293 0.393789" mass="0.5" diaginertia="0.000657336 0.000587019 0.000320645"/>
                    <joint name="joint_7"/>
                    <geom class="visual" mesh="bracelet_with_vision_link"/>
                    <geom class="collision" mesh="bracelet_with_vision_link"/>
                    <site name="pinch_site" pos="0 0 -0.061525" quat="0 1 0 0"/>
                    <!-- tool: mount + Velcro pad, frame = end_effector_link (pinch_site) -->
                    <body name="tool" pos="0 0 -0.061525" quat="0 1 0 0">
                      <geom name="tool_mount" type="cylinder" fromto="0 0 0 0 0 {TOOL_TIP - PAD_THICK:.4f}" size="0.022"
                            rgba="0.25 0.25 0.28 1" contype="2" conaffinity="0" group="2"/>
                      <body name="pad" pos="0 0 {TOOL_TIP - PAD_THICK / 2:.4f}">
                        <geom name="pad" type="cylinder" size="{PAD_RADIUS} {PAD_THICK / 2:.4f}" material="velcro_pad"
                              contype="2" conaffinity="0" group="2"/>
                        <site name="tool_tip" pos="0 0 {PAD_THICK / 2:.4f}" size="0.004" rgba="1 0 0 1"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Velcro ball -->
    <body name="ball" pos="2.7 0 0.6">
      <freejoint name="ball_joint"/>
      <geom name="ball" type="sphere" size="{BALL_RADIUS}" mass="{BALL_MASS}" material="velcro_ball"
            contype="1" conaffinity="6" friction="0.8 0.02 0.002" solref="0.005 1" solimp="0.9 0.95 0.001"/>
    </body>

    <!-- catapult (visual only), moved to each throw's launch point -->
    <body name="catapult" mocap="true" pos="3.0 -0.15 0.3">
      <geom type="box" pos="0.1 0 -0.06" size="0.12 0.07 0.03" rgba="0.2 0.45 0.85 1" contype="0" conaffinity="0" group="1"/>
      <geom type="capsule" fromto="0.18 0 -0.03 0.0 0 -0.0" size="0.012" rgba="0.2 0.45 0.85 1" contype="0" conaffinity="0" group="1"/>
      <geom type="cylinder" fromto="0.1 0 -0.09 0.1 0 -0.4" size="0.015" rgba="0.3 0.3 0.32 1" contype="0" conaffinity="0" group="1"/>
    </body>

    <!-- markers (visual only), moved from code -->
    <body name="goal_marker" mocap="true" pos="0 0 -5">
      <geom type="sphere" size="0.02" rgba="0.1 0.8 0.3 0.8" contype="0" conaffinity="0" group="1"/>
      <geom type="cylinder" size="{PAD_RADIUS} 0.001" euler="0 1.5708 0" rgba="0.1 0.8 0.3 0.18"
            contype="0" conaffinity="0" group="1"/>
    </body>
  </worldbody>

  <equality>
    <!-- Velcro: activated when the ball first touches the pad -->
    <weld name="velcro" body1="pad" body2="ball" active="false" solref="0.004 1"/>
  </equality>
</mujoco>
"""
