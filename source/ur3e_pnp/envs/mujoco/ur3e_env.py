import sys
import random
import numpy as np
import xml.etree.ElementTree as ET
from .mujoco_parser import MuJoCoParserClass
from .utils import prettify, sample_xyzs, rotation_matrix, add_title_to_img
from .ik import solve_ik
from .transforms import rpy2r, r2rpy
import os
import copy
import glfw

OBJECT_BODY_NAMES = ('body_apple', 'body_banana', 'body_obj_plate_11')


class UR3ePnPEnv:
    def __init__(self, 
                 xml_path,
                action_type='eef_pose', 
                state_type='joint_angle',
                seed = None,
                verbose = False,
                initial_joint_noise_deg = 0.0,
                headless = False):
        """
        args:
            xml_path: str, path to the xml file
            action_type: str, type of action space, 'eef_pose','delta_joint_angle' or 'joint_angle'
            state_type: str, type of state space, 'joint_angle' or 'ee_pose'
            seed: int, seed for random number generator
            verbose: bool, whether to print MuJoCo model/debug information
            initial_joint_noise_deg: float, uniform joint noise range applied at reset
        """
        # Load the xml file
        self.verbose = verbose
        self.initial_joint_noise_deg = float(initial_joint_noise_deg)
        self.headless = bool(headless)
        self.env = MuJoCoParserClass(name='Tabletop',rel_xml_path=xml_path,verbose=verbose)
        self.env.headless = self.headless
        # Set camera resolution to 640x480
        for viewport in self.env.cam_viewports:
            viewport.width = 640
            viewport.height = 480
        self.action_type = action_type
        self.state_type = state_type

        self.joint_names = ['shoulder_pan_joint',
                    'shoulder_lift_joint',
                    'elbow_joint',
                    'wrist_1_joint',
                    'wrist_2_joint',
                    'wrist_3_joint',]
        if not self.headless:
            self.init_viewer()
        self.reset(seed)

    def init_viewer(self):
        '''
        Initialize the viewer
        '''
        self.env.reset(step=False)
        self.env.init_viewer(
            distance          = 1.2,
            azimuth           = 180,             # Horizontal rotation in degrees.
            elevation         = -30,             # Vertical tilt in degrees.
            lookat            =[1.4, 0.6, 1.0],  # Look at the tabletop workspace center.
            transparent       = False,
            black_sky         = False,
            use_rgb_overlay = False,
            loc_rgb_overlay = 'top right',
        )
    def reset(self, seed = None):
        '''
        Reset the environment
        Move the robot to a initial position, set the object positions based on the seed
        '''
        self.env.reset(step=False)
        if seed != None: np.random.seed(seed=seed)
        q_init = np.deg2rad([0,-90,90,-90,-90,0])
        q_zero,ik_err_stack,ik_info = solve_ik(
            env = self.env,
            joint_names_for_ik = self.joint_names,
            body_name_trgt     = 'tcp_link',
            q_init       = q_init, # ik from zero pose
            p_trgt       = np.array([1.2,0.6,1.0]),
            R_trgt       = rpy2r(np.deg2rad([-90.,0.,-90.])),
        )
        q_zero = self._apply_initial_joint_noise(q_zero)
        self.env.forward(q=q_zero,joint_names=self.joint_names,increase_tick=False)

        self.grasp_joint_names = ['left_inner_knuckle_joint',
                                'left_outer_knuckle_joint',
                                'left_finger_joint',
                                'right_inner_knuckle_joint',
                                'right_outer_knuckle_joint',
                                'right_finger_joint',]
        
        self.env.forward(q=np.zeros(6),joint_names=self.grasp_joint_names,increase_tick=False)


        # set plate position
        plate_xyz = np.array([1.25, 0.3, 0.75])
        self.env.set_p_base_body(body_name='body_obj_plate_11',p=plate_xyz)
        self.env.set_R_base_body(body_name='body_obj_plate_11',R=np.eye(3,3))
        self._zero_free_body_velocity('body_obj_plate_11')

        # Set object positions
        obj_xyzs = sample_xyzs(
            1,
            x_range   = [+1.25,+1.35],
            y_range   = [+0.8,+0.9],           
            z_range   = [0.8,0.8],
            min_dist  = 0.1,
            xy_margin = 0.0
        )
        self.env.set_p_base_body(body_name='body_apple',p=obj_xyzs[0,:])\
        # Random yaw rotation around the z axis.
        theta_apple = np.random.uniform(0, np.pi)
        R_apple = rpy2r(np.array([0, 0, theta_apple]))
        self.env.set_R_base_body(body_name='body_apple',R=R_apple)
        self._zero_free_body_velocity('body_apple')
        obj_xyzs = sample_xyzs(
            1,
            x_range   = [+1.3,+1.4],
            y_range   = [+0.55,+0.65],
            z_range   = [0.8,0.8],
            min_dist  = 0.1,
            xy_margin = 0.0
        )
        self.env.set_p_base_body(body_name='body_banana',p=obj_xyzs[0,:])
        # Random yaw rotation around the z axis.
        theta_banana = np.random.uniform(0, np.pi)
        R_banana = rpy2r(np.array([0, 0, theta_banana]))
        self.env.set_R_base_body(body_name='body_banana',R=R_banana)
        self._zero_free_body_velocity('body_banana')
        self.env.forward(increase_tick=False)

        # Set the initial pose of the robot
        self.last_q = copy.deepcopy(q_zero)
        self.q = np.concatenate([q_zero, np.array([0.0])])
        self.p0, self.R0 = self.env.get_pR_body(body_name='tcp_link')
        apple_init_pose, banana_init_pose, plate_init_pose = self.get_obj_pose()
        self.obj_init_pose = np.concatenate([apple_init_pose, banana_init_pose, plate_init_pose],dtype=np.float32)
        for _ in range(200):
            self.step_env()
        self.set_instruction('banana')
        if self.verbose:
            print("DONE INITIALIZATION")
        self.gripper_state = False
        self.past_chars = []

    def _zero_free_body_velocity(self, body_name):
        body = self.env.model.body(body_name)
        body_id = int(body.id)
        if int(self.env.model.body_jntnum[body_id]) <= 0:
            return
        jntadr = int(body.jntadr[0])
        if jntadr < 0:
            return
        qveladr = int(self.env.model.jnt_dofadr[jntadr])
        self.env.data.qvel[qveladr:qveladr + 6] = 0.0

    def _apply_initial_joint_noise(self, q):
        if self.initial_joint_noise_deg <= 0:
            return q
        noise = np.random.uniform(
            low=-np.deg2rad(self.initial_joint_noise_deg),
            high=np.deg2rad(self.initial_joint_noise_deg),
            size=len(self.joint_names),
        )
        joint_idxs = [self.env.joint_names.index(joint_name) for joint_name in self.joint_names]
        q_mins = self.env.joint_ranges[joint_idxs, 0]
        q_maxs = self.env.joint_ranges[joint_idxs, 1]
        return np.clip(q + noise, q_mins, q_maxs)

    def is_gripper_open(self, threshold=0.1):
        gripper_q = np.asarray(self.env.get_qpos_joint('left_finger_joint')).reshape(-1)
        return bool(float(gripper_q[0]) <= threshold)

    def set_instruction(self, given = None):
        """
        Set the instruction for the task
        """
        if given is None:
            obj_candidates = ['apple', 'banana']
            obj1 = random.choice(obj_candidates)
            self.instruction = f'Place the {obj1} on the plate.'
            if obj1 == 'apple':
                self.obj_target = 'body_apple'
            else:
                self.obj_target = 'body_banana'
        else:
            self.instruction = given
            if 'apple' in self.instruction:
                self.obj_target = 'body_apple'
            elif 'banana' in self.instruction:
                self.obj_target = 'body_banana'
            else:
                raise ValueError('Instruction does not contain a valid object (apple or banana).')
            
    def step(self, action):
        '''
        Take a step in the environment
        args:
            action: np.array of shape (7,), action to take
        returns:
            state: np.array, state of the environment after taking the action
                - ee_pose: [px,py,pz,r,p,y]
                - joint_angle: [j1,j2,j3,j4,j5,j6]

        '''
        if self.action_type == 'eef_pose':
            q = self.env.get_qpos_joints(joint_names=self.joint_names)
            self.p0 += action[:3]
            self.R0 = self.R0.dot(rpy2r(action[3:6]))
            q ,ik_err_stack,ik_info = solve_ik(
                env                = self.env,
                joint_names_for_ik = self.joint_names,
                body_name_trgt     = 'tcp_link',
                q_init             = q,
                p_trgt             = self.p0,
                R_trgt             = self.R0,
                max_ik_tick        = 50,
                ik_stepsize        = 1.0,
                ik_eps             = 1e-2,
                ik_th              = np.radians(5.0),
                render             = False,
                verbose_warning    = False,
            )
        elif self.action_type == 'delta_joint_angle':
            q = action[:-1] + self.last_q
        elif self.action_type == 'joint_angle':
            q = action[:-1]
        else:
            raise ValueError('action_type not recognized')
        
        gripper_cmd = np.array([action[-1]])
        self.compute_q = q
        q = np.concatenate([q, gripper_cmd])

        self.q = q
        if self.state_type == 'joint_angle':
            return self.get_joint_state()
        elif self.state_type == 'ee_pose':
            return self.get_ee_pose()
        elif self.state_type == 'delta_q' or self.action_type == 'delta_joint_angle':
            dq =  self.get_delta_q()
            return dq
        else:
            raise ValueError('state_type not recognized')

    def step_env(self):
        self.q[-1] = 0.85 if self.q[-1] > 0.5 else 0.0
        self.env.step(self.q)

    def grab_image(self):
        '''
        grab images from the environment
        returns:
            rgb_agent: np.array, rgb image from the agent's view
            rgb_ego: np.array, rgb image from the egocentric
            rgb_side: np.array, rgb image from the side view
        '''
        self.rgb_agent = self.env.get_fixed_cam_rgb(
            cam_name='agentview')
        self.rgb_ego = self.env.get_fixed_cam_rgb(
            cam_name='egocentric')
        self.rgb_side = self.env.get_fixed_cam_rgb(
            cam_name='sideview')
        return self.rgb_agent, self.rgb_ego, self.rgb_side
        

    def render(self, idx = 0):
        '''
        Render the environment
        '''
        if self.headless:
            return
        self.env.plot_time()
        p_current, R_current = self.env.get_pR_body(body_name='tcp_link')
        R_current = R_current @ np.array([[1,0,0],[0,0,1],[0,1,0 ]])
        self.env.plot_sphere(p=p_current, r=0.02, rgba=[0.95,0.05,0.05,0.5])
        self.env.plot_capsule(p=p_current, R=R_current, r=0.01, h=0.2, rgba=[0.05,0.95,0.05,0.5])
        if not all(hasattr(self, name) for name in ("rgb_agent", "rgb_ego", "rgb_side")):
            self.grab_image()
        rgb_egocentric_view = add_title_to_img(self.rgb_ego,text='Egocentric View',shape=(640,480))
        rgb_agent_view = add_title_to_img(self.rgb_agent,text='Agent View',shape=(640,480))
        self.env.plot_T(p = np.array([0.1,0.0,1.0]), label=f"Episode {idx}", plot_axis=False, plot_sphere=False)
        self.env.viewer_rgb_overlay(rgb_agent_view,loc='top right')
        self.env.viewer_rgb_overlay(rgb_egocentric_view,loc='bottom right')
        rgb_side_view = add_title_to_img(self.rgb_side,text='Side View',shape=(640,480))
        self.env.viewer_rgb_overlay(rgb_side_view, loc='top left')
        self.env.viewer_text_overlay(text1='Key Pressed',text2='%s'%(self.env.get_key_pressed_list()))
        self.env.viewer_text_overlay(text1='Key Repeated',text2='%s'%(self.env.get_key_repeated_list()))
        if getattr(self, 'instruction', None) is not None:
            language_instructions = self.instruction
            self.env.viewer_text_overlay(text1='Language Instructions',text2=language_instructions)
        self.env.render()

    def get_joint_state(self):
        '''
        Get the joint state of the robot
        returns:
            q: np.array, joint angles of the robot + gripper state (0 for open, 1 for closed)
            [j1,j2,j3,j4,j5,j6,gripper]
        '''
        qpos = self.env.get_qpos_joints(joint_names=self.joint_names)
        gripper = self.env.get_qpos_joint('left_finger_joint')
        gripper_cmd = 1.0 if gripper[0] > 0.5 else 0.0
        return np.concatenate([qpos, [gripper_cmd]],dtype=np.float32)
    
    def teleop_robot(self):
        '''
        Teleoperate the robot using keyboard
        returns:
            action: np.array, action to take
            done: bool, True if the user wants to reset the teleoperation
        '''
        dpos = np.zeros(3)
        drot = np.eye(3)
        if self.env.is_key_pressed_repeat(key=glfw.KEY_S):
            dpos += np.array([0.007,0.0,0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_W):
            dpos += np.array([-0.007,0.0,0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_A):
            dpos += np.array([0.0,-0.007,0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_D):
            dpos += np.array([0.0,0.007,0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_UP):
            dpos += np.array([0.0,0.0,0.007])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_DOWN):
            dpos += np.array([0.0,0.0,-0.007])
        if  self.env.is_key_pressed_repeat(key=glfw.KEY_LEFT):
            drot = rotation_matrix(angle=0.1 * 0.3, direction=[0.0, 1.0, 0.0])[:3, :3]
        if  self.env.is_key_pressed_repeat(key=glfw.KEY_RIGHT):
            drot = rotation_matrix(angle=-0.1 * 0.3, direction=[0.0, 1.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_R):
            drot = rotation_matrix(angle=0.1 * 0.3, direction=[1.0, 0.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_F):
            drot = rotation_matrix(angle=-0.1 * 0.3, direction=[1.0, 0.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_Q):
            drot = rotation_matrix(angle=0.1 * 0.3, direction=[0.0, 0.0, 1.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_E):
            drot = rotation_matrix(angle=-0.1 * 0.3, direction=[0.0, 0.0, 1.0])[:3, :3]
        if self.env.is_key_pressed_once(key=glfw.KEY_Z):
            return np.zeros(7, dtype=np.float32), True
        if self.env.is_key_pressed_once(key=glfw.KEY_SPACE):
            self.gripper_state =  not  self.gripper_state
        drot = r2rpy(drot)
        action = np.concatenate([dpos, drot, np.array([self.gripper_state],dtype=np.float32)],dtype=np.float32)
        return action, False
    
    def get_delta_q(self):
        '''
        Get the delta joint angles of the robot
        returns:
            delta: np.array, delta joint angles of the robot + gripper state (0 for open, 1 for closed)
            [dj1,dj2,dj3,dj4,dj5,dj6,gripper]
        '''
        delta = self.compute_q - self.last_q
        self.last_q = copy.deepcopy(self.compute_q)
        gripper = self.env.get_qpos_joint('left_finger_joint')
        gripper_cmd = 1.0 if gripper[0] > 0.5 else 0.0
        return np.concatenate([delta, [gripper_cmd]],dtype=np.float32)

    def check_success(self):
        '''
        Check if the target object is placed on the plate.
        '''
        p_obj = self.env.get_p_body(self.obj_target)
        p_plate = self.env.get_p_body('body_obj_plate_11')
        obj_plate_z = p_obj[2] - p_plate[2]
        xy_ok = np.linalg.norm(p_obj[:2] - p_plate[:2]) < 0.1
        z_ok = 0.00 <= obj_plate_z <= 0.05
        return bool(xy_ok and z_ok and self.is_gripper_open(threshold=0.1))
    
    def get_obj_pose(self):
        '''
        returns: 
            p_apple: np.array, position of the apple
            p_banana: np.array, position of the banana
            p_plate: np.array, position of the plate
        '''
        p_apple = self.env.get_p_body('body_apple')
        p_banana = self.env.get_p_body('body_banana')
        p_plate = self.env.get_p_body('body_obj_plate_11')

        return p_apple, p_banana, p_plate

    def get_obj_scene_state(self):
        '''
        Return object positions and rotation matrices for replay.
        '''
        positions = []
        rotations = []
        for body_name in OBJECT_BODY_NAMES:
            p_body, R_body = self.env.get_pR_body(body_name=body_name)
            positions.append(p_body)
            rotations.append(R_body)
        return (
            np.asarray(positions, dtype=np.float32).reshape(-1),
            np.asarray(rotations, dtype=np.float32).reshape(-1),
        )

    def set_obj_scene_state(self, positions, rotations):
        '''
        Restore object positions and rotation matrices from a recorded frame.
        '''
        positions = np.asarray(positions, dtype=np.float32).reshape(len(OBJECT_BODY_NAMES), 3)
        rotations = np.asarray(rotations, dtype=np.float32).reshape(len(OBJECT_BODY_NAMES), 3, 3)
        for body_name, p_body, R_body in zip(OBJECT_BODY_NAMES, positions, rotations):
            self.env.set_p_base_body(body_name=body_name, p=p_body)
            self.env.set_R_base_body(body_name=body_name, R=R_body)
            self._zero_free_body_velocity(body_name)
        self.env.forward(increase_tick=False)
    
    def set_obj_pose(self, p_apple, p_banana, p_plate):
        '''
        Set the object poses
        args:
            p_apple: np.array, position of the apple
            p_banana: np.array, position of the banana
            p_plate: np.array, position of the plate
        '''
        positions = np.concatenate([p_apple, p_banana, p_plate])
        rotations = np.tile(np.eye(3, dtype=np.float32), (len(OBJECT_BODY_NAMES), 1, 1))
        self.set_obj_scene_state(positions, rotations)


    def get_ee_pose(self):
        '''
        get the end effector pose of the robot + gripper state
        '''
        p, R = self.env.get_pR_body(body_name='tcp_link')
        rpy = r2rpy(R)
        return np.concatenate([p, rpy],dtype=np.float32)
