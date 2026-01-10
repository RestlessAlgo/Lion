from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
import whole_body_tracking.tasks.tracking.mdp as mdp

from whole_body_tracking.robots.lion import LION_CFG, LION_ACTION_SCALE

from whole_body_tracking.tasks.tracking.config.lion.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking.tracking_env_cfg import TrackingEnvCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm

@configclass
class LionFlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = LION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = LION_ACTION_SCALE
        self.commands.motion.anchor_body_name = "base_link"
        self.commands.motion.body_names = [
            "base_link",
            "FL_hip_pitch_link",
            "FL_ankle_roll_link",
            "FR_hip_pitch_link",
            "FR_ankle_roll_link",
            "RL_hip_pitch_link",
            "RL_ankle_roll_link",
            "RR_hip_pitch_link",
            "RR_ankle_roll_link",
            "waist_pitch_link",
            "neck_roll_link",
            "head_yaw_link",
        ]
        
        # 相机设置：自由视角，不跟随机器人
        self.viewer.eye = (3.0, 3.0, 2.0)  # 相机位置
        self.viewer.lookat = (0.0, 0.0, 1.0)  # 看向位置
        self.viewer.origin_type = "world"  # 世界坐标系，不跟随机器人
        self.viewer.asset_name = None  # 不绑定到特定资产
        
        # 关闭调试可视化显示
        # self.commands.motion.debug_vis = False  # 关闭motion命令的调试可视化
        self.scene.contact_forces.debug_vis = False  # 关闭接触力可视化
        
        # 保持训练时的默认设置（自适应采样等）\
        self.rewards.motion_body_pos.weight = 1.5  # 从1.0增加到1.5
        self.rewards.motion_body_pos.params["std"] = 0.25  # 从0.15增加到0.25
        
        # 关节位置跟踪奖励：只针对四个脚的四个主要关节
        self.rewards.motion_joint_pos.params["joint_names"] = [
            r".*_hip_pitch_joint",
            r".*_hip_roll_joint",
            r".*_thigh_joint",
            r".*_calf_joint",
        ]
        self.rewards.motion_joint_pos.params["std"] = 0.3  # 调整标准差，使奖励更平滑

        self.terminations.ee_body_pos.params["body_names"] = [
            "FL_ankle_roll_link",  
            "FR_ankle_roll_link", 
            "RL_ankle_roll_link",     
            "RR_ankle_roll_link",
            "neck_pitch_link",
            "neck_roll_link",
            "waist_yaw_link",
            "waist_pitch_link",
        ]
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces",
            body_names=[
                r"^(?!FL_ankle_roll_link$)(?!FR_ankle_roll_link$)(?!RL_ankle_roll_link$)(?!RR_ankle_roll_link$).+$"
            ],
        )
        # 如需演示模式，请使用 Tracking-Flat-Lion-Play-v0
        
        # 修复base_com事件配置，使用base_link而不是torso_link
        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
                "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
            },
        )

@configclass
class LionFlatWoEnvCfg(LionFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None
        self.events.physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.5, 3),
                "dynamic_friction_range": (0.5, 3),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 64,
            },
        )

