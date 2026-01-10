import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from whole_body_tracking.assets import ASSET_DIR
ARMATURE_3536 = 0.00419#head_up_lr_3
ARMATURE_4438 = 0.008419#waist_left_right,head_donw_lr
ARMATURE_5047 = 0.044277#leg,waist_middle

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_4438 = 30
STIFFNESS_5047 = 80
STIFFNESS_3536 = 10

DAMPING_4438 = 0.6
DAMPING_5047 = 1.1
DAMPING_3536 = 0.3

LION_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/hightorque/pi_plus_34dof_251222/urdf/pi_plus_34dof_251222.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.351),
        joint_pos={
            ".*_hip_pitch_joint": -0.12,
            ".*_hip_roll_joint": -0.169,
            ".*_thigh_joint": 0.13,
            ".*_calf_joint": -0.14,
            ".*_ankle_pitch_joint": 0.03,
            ".*_ankle_roll_joint": 0.22,
            "neck_pitch_joint": -0.187,
            "neck_roll_joint": 0.25,
            "head_pitch_joint": -0.187,
            "head_roll_joint": 0.40,
            "head_yaw_joint": -0.14,
            "l_eyelash_joint": 0.00,
            "r_eyelash_joint": 0.00,
            "mouth_joint": 0.00,
            "waist_roll_joint": 0.43,
            "waist_yaw_joint": -0.47,
            "waist_pitch_joint": 0.21,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_thigh_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_calf_joint",
            ],
            effort_limit_sim={
                ".*_thigh_joint": 30.0,
                ".*_hip_roll_joint": 30.0,
                ".*_hip_pitch_joint": 30.0,
                ".*_calf_joint": 30.0,
            },
            velocity_limit_sim={
                ".*_thigh_joint": 8.0,
                ".*_hip_roll_joint": 8.0,
                ".*_hip_pitch_joint": 8.0,
                ".*_calf_joint": 8.0,
            },
            stiffness={
                ".*_hip_pitch_joint": STIFFNESS_5047,
                ".*_hip_roll_joint": STIFFNESS_5047,
                ".*_thigh_joint": STIFFNESS_5047,
                ".*_calf_joint": STIFFNESS_5047,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_5047,
                ".*_hip_roll_joint": DAMPING_5047,
                ".*_thigh_joint": DAMPING_5047,
                ".*_calf_joint": DAMPING_5047,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_5047,
                ".*_hip_roll_joint": ARMATURE_5047,
                ".*_thigh_joint": ARMATURE_5047,
                ".*_calf_joint": ARMATURE_5047,
            },
        ),
        "feet": ImplicitActuatorCfg(
            effort_limit_sim=30.0,
            velocity_limit_sim=17.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=STIFFNESS_5047,
            damping=DAMPING_5047,
            armature=ARMATURE_5047,
        ),
        "eyelash": ImplicitActuatorCfg(
            joint_names_expr=["l_eyelash_joint", "r_eyelash_joint"],
            effort_limit_sim=5.0,  # 根据XML中的ctrlrange="-5 5"设置
            velocity_limit_sim=17.0,
            stiffness=STIFFNESS_3536,  # 使用较低的刚度
            damping=DAMPING_3536,  # 使用较低的阻尼
            armature=ARMATURE_3536,
        ),
        
        "waist": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_roll_joint",
                "waist_yaw_joint",
                "waist_pitch_joint",
            ],
            effort_limit_sim={
                "waist_roll_joint": 20.0,
                "waist_yaw_joint": 20.0,
                "waist_pitch_joint": 40.0,
            },
            velocity_limit_sim={
                "waist_roll_joint": 17.0,
                "waist_yaw_joint": 17.0,
                "waist_pitch_joint": 17.0,
            },
            stiffness={
                "waist_roll_joint": STIFFNESS_4438,
                "waist_yaw_joint": STIFFNESS_4438,
                "waist_pitch_joint": STIFFNESS_5047,
            },
            damping={
                "waist_roll_joint": DAMPING_4438,
                "waist_yaw_joint": DAMPING_4438,
                "waist_pitch_joint": DAMPING_5047,
            },
            armature={
                "waist_roll_joint": ARMATURE_4438,
                "waist_yaw_joint": ARMATURE_4438,
                "waist_pitch_joint": ARMATURE_5047,
            },
        ),
        "head": ImplicitActuatorCfg(
            joint_names_expr=[
                "head_pitch_joint",
                "head_roll_joint",
                "head_yaw_joint",
                "neck_pitch_joint",
                "neck_roll_joint",
            ],
            effort_limit_sim={
                "head_pitch_joint": 20.0,
                "head_roll_joint": 20.0,
                "head_yaw_joint": 20.0,
                "neck_pitch_joint": 20.0,
                "neck_roll_joint": 20.0,
            },
            velocity_limit_sim={
                "head_pitch_joint": 17.0,
                "head_roll_joint": 17.0,
                "head_yaw_joint": 17.0,
                "neck_pitch_joint": 17.0,
                "neck_roll_joint": 17.0,
            },
            stiffness={
                "head_pitch_joint": STIFFNESS_3536,
                "head_roll_joint": STIFFNESS_3536,
                "head_yaw_joint": STIFFNESS_3536,
                "neck_pitch_joint": STIFFNESS_3536,
                "neck_roll_joint": STIFFNESS_3536,
            },
            damping={
                "head_pitch_joint": DAMPING_3536,
                "head_roll_joint": DAMPING_3536,
                "head_yaw_joint": DAMPING_3536,
                "neck_pitch_joint": DAMPING_3536,
                "neck_roll_joint": DAMPING_3536,
            },
            armature={
                "head_pitch_joint": ARMATURE_3536,
                "head_roll_joint": ARMATURE_3536,
                "head_yaw_joint": ARMATURE_3536,
                "neck_pitch_joint": ARMATURE_3536,
                "neck_roll_joint": ARMATURE_3536,
            },
        ),
    },
)

LION_ACTION_SCALE = {}
for a in LION_CFG.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            LION_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
