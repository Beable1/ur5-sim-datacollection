from pathlib import Path
#import gymnasium as gym
import os
import imageio
import numpy
import torch
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy, Image
import threading
from tf2_msgs.msg import TFMessage
from scipy.spatial.transform import Rotation as R
import numpy as np
import cv2
from cv_bridge import CvBridge
import copy
from math import sin, cos, pi

bridge = CvBridge()

tool_pose_xy = [0.0, 0.0] # tool(end effector) pose
tbar_pose_xyw = [0.0, 0.0, 0.0]
vid_H = 360
vid_W = 640
wrist_camera_image = np.zeros((vid_H, vid_W, 3), np.uint8)
top_camera_image = np.zeros((vid_H, vid_W, 3), np.uint8)

from lerobot.policies.act.modeling_act import ACTPolicy

# Create a directory to store the video of the evaluation
#output_directory = Path("outputs/eval/example_pusht_diffusion")
#output_directory.mkdir(parents=True, exist_ok=True)

# Select your device
device = "cuda"

# Provide model path(s):
# - LEROBOT_MODEL_PATH: can be an ACT pretrained dir (with config.json), an RL finetune dir (with last_checkpoint.pt or policy_*.pt), or a .pt file
# - LEROBOT_BASE_PRETRAINED: required if LEROBOT_MODEL_PATH points to an RL finetune checkpoint (to build the ACT architecture)

def _is_act_pretrained_dir(path: Path) -> bool:
    try:
        return path.is_dir() and (path / "config.json").exists()
    except Exception:
        return False

def _find_rl_checkpoint(path: Path) -> Path | None:
    if path.is_file() and path.suffix == ".pt":
        return path
    if not path.is_dir():
        return None
    ckpt = path / "last_checkpoint.pt"
    if ckpt.exists():
        return ckpt
    # fallback: newest policy_*.pt
    candidates = sorted(path.glob("policy_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None

def load_policy_flexible(model_path: Path, device: str, base_pretrained: Path | None) -> ACTPolicy:
    # Case 1: ACT pretrained directory (with config.json)
    if _is_act_pretrained_dir(model_path):
        print(f"Loading ACT pretrained directory: {model_path}")
        policy_local = ACTPolicy.from_pretrained(model_path)
        policy_local.to(device)
        policy_local.eval()
        return policy_local

    # Case 2: RL finetune checkpoint (dir or file). Need base ACT to build weights.
    rl_ckpt = _find_rl_checkpoint(model_path)
    if rl_ckpt is not None:
        if base_pretrained is None or not _is_act_pretrained_dir(base_pretrained):
            raise FileNotFoundError(
                "RL checkpoint detected but LEROBOT_BASE_PRETRAINED is not set to a valid ACT pretrained directory (missing config.json)."
            )
        print(f"Loading RL checkpoint: {rl_ckpt}\nUsing ACT base: {base_pretrained}")
        policy_local = ACTPolicy.from_pretrained(base_pretrained)
        try:
            data = torch.load(rl_ckpt, map_location="cpu")
            state_dict = data.get("state_dict", data)
            policy_local.load_state_dict(state_dict)  # type: ignore[arg-type]
        except Exception as e:
            raise RuntimeError(f"Failed to load RL checkpoint '{rl_ckpt}': {e}")
        policy_local.to(device)
        policy_local.eval()
        return policy_local

    # If none matched, raise a helpful error
    raise FileNotFoundError(
        f"Model path '{model_path}' is not a valid ACT pretrained dir and no RL checkpoint (.pt) found."
    )

# Resolve paths from environment or defaults
model_path_env = os.getenv("LEROBOT_MODEL_PATH", str(Path("~/lerobot/outputs/rl_finetune/").expanduser()))
base_pretrained_env = os.getenv("LEROBOT_BASE_PRETRAINED", "").strip()
model_path_resolved = Path(model_path_env).expanduser()
base_pretrained_resolved = Path(base_pretrained_env).expanduser() if base_pretrained_env else None

# Load policy with flexible logic
policy = load_policy_flexible(model_path_resolved, device, base_pretrained_resolved)

# Initialize evaluation environment to render two observation types:
# an image of the scene and state/position of the agent. The environment
# also automatically stops running after 300 interactions/steps.

# We can verify that the shapes of the features expected by the policy match the ones from the observations
# produced by the environment
print(policy.config.input_features)
#print(env.observation_space)

# Similarly, we can check that the actions produced by the policy will match the actions expected by the
# environment
print(policy.config.output_features)
#print(env.action_space)

# Reset the policy and environments to prepare for rollout
policy.reset()
#numpy_observation, info = env.reset(seed=42)

# Prepare to collect every rewards and all the frames of the episode,
# from initial state to final state.
rewards = []
frames = []

# Render frame of the initial state
#frames.append(env.render())

step = 0
done = False

class Get_End_Effector_Pose(Node):

    def __init__(self):
        super().__init__('get_modelstate')
        self.subscription = self.create_subscription(
            TFMessage,
            '/isaac_tf',
            self.listener_callback,
            10)
        self.subscription

        self.euler_angles = np.array([0.0, 0.0, 0.0], float)

    def listener_callback(self, data):
        global tool_pose_xy, tbar_pose_xyw

        # 0:tool
        tool_pose = data.transforms[0].transform.translation
        tool_pose_xy[0] = tool_pose.y
        tool_pose_xy[1] = tool_pose.x

        # 1:tbar
        tbar_translation  = data.transforms[1].transform.translation       
        tbar_rotation = data.transforms[1].transform.rotation 
        tbar_pose_xyw[0] = tbar_translation.y
        tbar_pose_xyw[1] = tbar_translation.x
        self.euler_angles[:] = R.from_quat([tbar_rotation.x, tbar_rotation.y, tbar_rotation.z, tbar_rotation.w]).as_euler('xyz', degrees=False)
        tbar_pose_xyw[2] = self.euler_angles[2]

class Wrist_Camera_Subscriber(Node):

    def __init__(self):
        super().__init__('wrist_camera_subscriber')
        self.subscription = self.create_subscription(
            Image,
            '/rgb_wrist',
            self.camera_callback,
            10)
        self.subscription 

    def camera_callback(self, data):
        global wrist_camera_image
        # interpolation https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html
        wrist_camera_image = cv2.resize(bridge.imgmsg_to_cv2(data, "bgr8"), (vid_W, vid_H), cv2.INTER_LINEAR)

class Top_Camera_Subscriber(Node):

    def __init__(self):
        super().__init__('top_camera_subscriber')
        self.subscription = self.create_subscription(
            Image,
            '/rgb_top',
            self.camera_callback,
            10)
        self.subscription 

    def camera_callback(self, data):
        global top_camera_image
        top_camera_image = cv2.resize(bridge.imgmsg_to_cv2(data, "bgr8"), (vid_W, vid_H), cv2.INTER_LINEAR)

class Action_Publisher(Node):

    def __init__(self):
        super().__init__('Joy_Publisher')
        Hz = 10 # publish rate
        
        self.pub_joy = self.create_publisher(Joy, '/joy', 10)
        self.joy_commands = Joy()
        self.joy_commands.axes = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        self.joy_commands.buttons = [0,0,0,0,0,0,0,0,0,0,0,0,0]
        self.timer = self.create_timer(1/Hz, self.timer_callback)

        # image of a T shape on the table
        self.initial_image = cv2.imread(os.environ['HOME'] + "/ur5_simulation/images/stand_top_plane.png")
        self.initial_image = cv2.rotate(self.initial_image, cv2.ROTATE_90_COUNTERCLOCKWISE)

        self.pub_img = self.create_publisher(Image, '/pushT_image', 10)
        self.tool_radius = 10 # millimeters
        self.scale = 1.639344 # mm/pix
        self.C_W = 182 # pix
        self.C_H = 152 # pix
        self.OBL1 = int(150/self.scale)
        self.OBL2 = int(120/self.scale)
        self.OBW = int(30/self.scale)
        # radius of the tool
        self.radius = int(10/self.scale)
        # Initialize overlap masks like in data_collection.py
        self.Tbar_region = np.zeros((self.initial_image.shape[0], self.initial_image.shape[1]), np.uint8)
        self.T_image = cv2.imread(os.environ['HOME'] + "/ur5_simulation/images/stand_top_plane_filled.png")
        self.T_image = cv2.rotate(self.T_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        img_gray = cv2.cvtColor(self.T_image, cv2.COLOR_BGR2GRAY)
        thr, img_th = cv2.threshold(img_gray, 100, 255, cv2.THRESH_BINARY)
        self.blue_region = cv2.bitwise_not(img_th)
        self.blue_region_sum = cv2.countNonZero(self.blue_region)
        self.prev_sum = 0.0

        self.top_camera_array = []
        self.state_image_array = []

    def timer_callback(self):
        global tool_pose_xy, tbar_pose_xyw, action, wrist_camera_image, top_camera_image

        self.joy_commands.header.frame_id = "joy"
        self.joy_commands.header.stamp = joy_publisher.get_clock().now().to_msg()
        
        base_image = copy.copy(self.initial_image)
        # reset region mask
        self.Tbar_region[:] = 0
        #print(f"tbar_pose_xyw:{tbar_pose_xyw}")
        #self.Tbar_region[:] = 0

        x = int((tool_pose_xy[0]*1000 + 300)/self.scale)
        y = int((tool_pose_xy[1]*1000 - 320)/self.scale)
        #print(f"x, y:{x}, {y}")
        cv2.circle(base_image, center=(x, y), radius=self.radius, color=(100, 100, 100), thickness=cv2.FILLED)        
        
        # horizontal part of T
        x1 = tbar_pose_xyw[0]
        y1 = tbar_pose_xyw[1]
        th1 = -tbar_pose_xyw[2] - pi/2
        dx1 = -self.OBW/2*cos(th1 - pi/2)
        dy1 = -self.OBW/2*sin(th1 - pi/2)
        self.tbar1_ob = [[int(cos(th1)*self.OBL1/2     - sin(th1)*self.OBW/2   + dx1 + self.C_W + 1000*x1/self.scale), int(sin(th1)*self.OBL1/2    + cos(th1)*self.OBW/2   + dy1 + (1000*y1-320)/self.scale)],
                         [int(cos(th1)*self.OBL1/2    - sin(th1)*(-self.OBW/2)+ dx1 + self.C_W + 1000*x1/self.scale), int(sin(th1)*self.OBL1/2    + cos(th1)*(-self.OBW/2)+ dy1 + (1000*y1-320)/self.scale)],
                         [int(cos(th1)*(-self.OBL1/2) - sin(th1)*(-self.OBW/2)+ dx1 + self.C_W + 1000*x1/self.scale), int(sin(th1)*(-self.OBL1/2) + cos(th1)*(-self.OBW/2)+ dy1 + (1000*y1-320)/self.scale)],
                         [int(cos(th1)*(-self.OBL1/2) - sin(th1)*self.OBW/2   + dx1 + self.C_W + 1000*x1/self.scale), int(sin(th1)*(-self.OBL1/2) + cos(th1)*self.OBW/2   + dy1 + (1000*y1-320)/self.scale)]]  
        pts1_ob = np.array(self.tbar1_ob, np.int32)
        cv2.fillPoly(base_image, [pts1_ob], (0, 0, 180))
        cv2.fillPoly(self.Tbar_region, [pts1_ob], 255)
        
        #vertical part of T
        th2 = -tbar_pose_xyw[2] - pi
        dx2 = self.OBL2/2*cos(th2)
        dy2 = self.OBL2/2*sin(th2)
        self.tbar2_ob = [[int(cos(th2)*self.OBL2/2    - sin(th2)*self.OBW/2    + dx2 + self.C_W + 1000*x1/self.scale), int(sin(th2)*self.OBL2/2    + cos(th2)*self.OBW/2   + dy2 + (1000*y1-320)/self.scale)],
                         [int(cos(th2)*self.OBL2/2    - sin(th2)*(-self.OBW/2)+ dx2 + self.C_W + 1000*x1/self.scale), int(sin(th2)*self.OBL2/2    + cos(th2)*(-self.OBW/2)+ dy2 + (1000*y1-320)/self.scale)],
                         [int(cos(th2)*(-self.OBL2/2) - sin(th2)*(-self.OBW/2)+ dx2 + self.C_W + 1000*x1/self.scale), int(sin(th2)*(-self.OBL2/2) + cos(th2)*(-self.OBW/2)+ dy2 + (1000*y1-320)/self.scale)],
                         [int(cos(th2)*(-self.OBL2/2) - sin(th2)*self.OBW/2   + dx2 + self.C_W + 1000*x1/self.scale), int(sin(th2)*(-self.OBL2/2) + cos(th2)*self.OBW/2   + dy2 + (1000*y1-320)/self.scale)]]  
        pts2_ob = np.array(self.tbar2_ob, np.int32)
        cv2.fillPoly(base_image, [pts2_ob], (0, 0, 180))
        cv2.fillPoly(self.Tbar_region, [pts2_ob], 255)

        '''
        common_part = cv2.bitwise_and(self.blue_region, self.Tbar_region)
        common_part_sum = cv2.countNonZero(common_part)
        sum = common_part_sum/self.blue_region_sum
        sum_dif = sum - self.prev_sum
        self.prev_sum = sum
        #print(f"common_part %:{sum_dif}")
        '''

        cv2.circle(base_image, center=(int(self.C_W + 1000*x1/self.scale), int((1000*y1-320)/self.scale)), radius=2, color=(0, 200, 0), thickness=cv2.FILLED)  

        img_msg = bridge.cv2_to_imgmsg(base_image)  
        self.pub_img.publish(img_msg) 

        # Compute overlap (accuracy) and stop at 0.90
        common_part = cv2.bitwise_and(self.blue_region, self.Tbar_region)
        common_part_sum = cv2.countNonZero(common_part)
        sum = common_part_sum/self.blue_region_sum if self.blue_region_sum > 0 else 0.0
        print(f"anlık doğruluk: {sum:.3f}")
        if sum >= 0.90:
            print('\033[31m' + f'%90 doğruluğa ULAŞTI: {sum:.3f}' + '\033[0m')
            # send zero command once then stop
            self.joy_commands.axes[0] = 0.0
            self.joy_commands.axes[1] = 0.0
            self.pub_joy.publish(self.joy_commands)
            rclpy.shutdown()
            return

        # Prepare observation for the policy running in Pytorch
        print(f"tool_pose_xy:{tool_pose_xy}")
        state = torch.from_numpy(np.array(tool_pose_xy))
        image = torch.from_numpy(base_image)

        # Convert to float32 with image from channel first in [0,255]
        # to channel last in [0,1]
        state = state.to(torch.float32)
        image = image.to(torch.float32) / 255
        image = image.permute(2, 0, 1)

        # Send data tensors from CPU to GPU
        state = state.to(device, non_blocking=True)
        image = image.to(device, non_blocking=True)

        # Add extra (empty) batch dimension, required to forward the policy
        state = state.unsqueeze(0)
        image = image.unsqueeze(0)

        # Create the policy input dictionary
        observation = {
            "observation.state": state,
            "observation.image": image,
        }

        # Predict the next action with respect to the current observation
        with torch.inference_mode():
            action = policy.select_action(observation)

        # Prepare the action for the environment
        numpy_action = action.squeeze(0).to("cpu").numpy()
        # Clip to safe range like finetune script
        numpy_action = np.clip(numpy_action, -1.0, 1.0)

        print(f"numpy_action:{numpy_action}")
        self.joy_commands.axes[0] = float(numpy_action[0])
        self.joy_commands.axes[1] = float(numpy_action[1])

        self.pub_joy.publish(self.joy_commands)

if __name__ == '__main__':
    rclpy.init(args=None)

    get_end_effector_pose = Get_End_Effector_Pose()
    joy_publisher = Action_Publisher()
    #wrist_camera_subscriber = Wrist_Camera_Subscriber()
    #top_camera_subscriber = Top_Camera_Subscriber()

    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(get_end_effector_pose)
    executor.add_node(joy_publisher)
    #executor.add_node(wrist_camera_subscriber)
    #executor.add_node(top_camera_subscriber)

    executor_thread = threading.Thread(target=executor.spin, daemon=True)
    executor_thread.start()

    rate = joy_publisher.create_rate(2)
    try:
        while rclpy.ok():
            rate.sleep()
    except KeyboardInterrupt:
        pass

    rclpy.shutdown()
    executor_thread.join()
