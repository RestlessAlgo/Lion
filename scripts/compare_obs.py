#!/usr/bin/env python3
"""
对比Isaac Sim和MuJoCo的初始状态观测量差异
"""

import numpy as np
import os
import argparse

def load_observations(isaacsim_dir, mujoco_dir, frame_limit=5):
    """加载观测量文件"""
    isaacsim_obs = {}
    mujoco_obs = {}

    # 加载Isaac Sim观测量
    for frame in range(frame_limit):
        isaacsim_file = os.path.join(isaacsim_dir, f'frame_{frame}.npy')
        if os.path.exists(isaacsim_file):
            isaacsim_obs[frame] = np.load(isaacsim_file)

    # 加载MuJoCo观测量
    for frame in range(frame_limit):
        mujoco_file = os.path.join(mujoco_dir, f'frame_{frame}.npy')
        if os.path.exists(mujoco_file):
            mujoco_obs[frame] = np.load(mujoco_file)

    return isaacsim_obs, mujoco_obs

def compare_observations(isaacsim_obs, mujoco_obs, robot_config):
    """对比观测量"""

    print("="*100)
    print("🔄 Isaac Sim vs MuJoCo 初始状态对比分析")
    print("="*100)

    # 获取配置
    cfg = robot_config
    num_joints = len(cfg["joint_names"])

    # 对比每一帧
    for frame in sorted(set(isaacsim_obs.keys()) & set(mujoco_obs.keys())):
        print(f"\n{'='*80}")
        print(f"帧 {frame} 对比分析")
        print(f"{'='*80}")

        isaac_obs = isaacsim_obs[frame]
        mujoco_obs_frame = mujoco_obs[frame]

        print(f"Isaac Sim Obs Shape: {isaac_obs.shape}")
        print(f"MuJoCo Obs Shape: {mujoco_obs_frame.shape}")
        print(f"期望 Obs Shape: {cfg['num_obs']}")

        if isaac_obs.shape != mujoco_obs_frame.shape:
            print("⚠️  形状不匹配！")
            continue

        # 计算差异
        diff = isaac_obs - mujoco_obs_frame
        abs_diff = np.abs(diff)

        print("\n整体对比:")
        print(f"  最大绝对差异: {np.max(abs_diff):.8f}")
        print(f"  平均绝对差异: {np.mean(abs_diff):.8f}")
        print(f"  RMS差异: {np.sqrt(np.mean(diff**2)):.8f}")

        # 分析各组件差异
        print("\n各组件差异分析:")
        components = [
            ("Motion Input (joint_pos)", slice(0, num_joints), "关节位置输入"),
            ("Motion Input (joint_vel)", slice(num_joints, 2*num_joints), "关节速度输入"),
            ("Motion Ref Ori 6D", slice(2*num_joints, 2*num_joints+6), "运动参考方向"),
            ("Angular Velocity", slice(2*num_joints+6, 2*num_joints+9), "角速度"),
            ("Joint Pos Diff", slice(2*num_joints+9, 3*num_joints+9), "关节位置差异"),
            ("Joint Vel", slice(3*num_joints+9, 4*num_joints+9), "关节速度"),
            ("Action Buffer", slice(4*num_joints+9, None), "动作缓冲区")
        ]

        for name, comp_slice, desc in components:
            if comp_slice.start < len(diff):
                comp_diff = diff[comp_slice]
                comp_abs_diff = np.abs(comp_diff)

                print(f"  {name:<20} | Max: {np.max(comp_abs_diff):>8.6f} | Mean: {np.mean(comp_abs_diff):>8.6f} | RMS: {np.sqrt(np.mean(comp_diff**2)):>8.6f} | {desc}")

        # 详细分析前几个关节的差异
        print("\n前10个关节的详细差异 (关节位置差异):")
        joint_pos_diff_slice = slice(2*num_joints+9, min(3*num_joints+9, len(diff)))
        joint_pos_diff = diff[joint_pos_diff_slice][:10]

        print("  关节索引 | Isaac Sim | MuJoCo | 差异 | 关节名")
        print("  ----------|-----------|--------|------|--------")
        for i, (isaac_val, mujoco_val, diff_val) in enumerate(zip(
            isaac_obs[joint_pos_diff_slice][:10],
            mujoco_obs_frame[joint_pos_diff_slice][:10],
            joint_pos_diff
        )):
            joint_name = cfg["joint_names"][i] if i < len(cfg["joint_names"]) else f"joint_{i}"
            print("2d")

        # 检查是否有显著差异
        significant_diff_threshold = 0.01  # 1cm或1度
        significant_indices = np.where(abs_diff > significant_diff_threshold)[0]

        if len(significant_indices) > 0:
            print(f"\n⚠️  发现 {len(significant_indices)} 个显著差异 (> {significant_diff_threshold}):")
            for idx in significant_indices[:20]:  # 只显示前20个
                component_name = "未知"
                for name, comp_slice, desc in components:
                    if comp_slice.start <= idx < (comp_slice.stop if comp_slice.stop is not None else len(diff)):
                        component_name = name
                        break

                print("4d")
            if len(significant_indices) > 20:
                print(f"    ... 还有 {len(significant_indices) - 20} 个显著差异")
        else:
            print(f"\n✓  所有观测量差异都在可接受范围内 (< {significant_diff_threshold})")

def main():
    parser = argparse.ArgumentParser(description="对比Isaac Sim和MuJoCo的观测量")
    parser.add_argument("--robot", choices=["hi", "pi_plus", "lion"], required=True)
    parser.add_argument("--isaacsim_dir", default="/tmp/isaacsim_obs", help="Isaac Sim观测量目录")
    parser.add_argument("--mujoco_dir", default="/tmp/mujoco_obs", help="MuJoCo观测量目录")
    parser.add_argument("--frames", type=int, default=5, help="对比的帧数")

    args = parser.parse_args()

    # 机器人配置
    ROBOT_CONFIGS = {
        "hi": {"num_actions": 23, "num_obs": 124, "joint_names": ["l_hip_pitch_joint", "l_hip_roll_joint", "l_hip_thigh_joint", "l_hip_calf_joint", "l_ankle_pitch_joint", "l_ankle_roll_joint", "r_hip_pitch_joint", "r_hip_roll_joint", "r_hip_thigh_joint", "r_hip_calf_joint", "r_ankle_pitch_joint", "r_ankle_roll_joint", "waist_yaw_joint", "l_shoulder_pitch_joint", "l_shoulder_roll_joint", "l_upper_arm_joint", "l_elbow_joint", "l_wrist_joint", "r_shoulder_pitch_joint", "r_shoulder_roll_joint", "r_upper_arm_joint", "r_elbow_joint", "r_wrist_joint"]},
        "pi_plus": {"num_actions": 22, "num_obs": 119, "joint_names": ["l_hip_pitch_joint", "l_hip_roll_joint", "l_thigh_joint", "l_calf_joint", "l_ankle_pitch_joint", "l_ankle_roll_joint", "l_shoulder_pitch_joint", "l_shoulder_roll_joint", "l_upper_arm_joint", "l_elbow_joint", "l_wrist_joint", "r_hip_pitch_joint", "r_hip_roll_joint", "r_thigh_joint", "r_calf_joint", "r_ankle_pitch_joint", "r_ankle_roll_joint", "r_shoulder_pitch_joint", "r_shoulder_roll_joint", "r_upper_arm_joint", "r_elbow_joint", "r_wrist_joint"]},
        "lion": {"num_actions": 35, "num_obs": 184, "joint_names": ["FL_hip_pitch_joint", "FR_hip_pitch_joint", "neck_pitch_joint", "waist_roll_joint", "FL_hip_roll_joint", "FR_hip_roll_joint", "neck_roll_joint", "waist_yaw_joint", "FL_thigh_joint", "FR_thigh_joint", "head_pitch_joint", "waist_pitch_joint", "FL_calf_joint", "FR_calf_joint", "head_roll_joint", "RL_hip_pitch_joint", "RR_hip_pitch_joint", "FL_ankle_pitch_joint", "FR_ankle_pitch_joint", "head_yaw_joint", "RL_hip_roll_joint", "RR_hip_roll_joint", "FL_ankle_roll_joint", "FR_ankle_roll_joint", "l_eyelash_joint", "mouth_joint", "r_eyelash_joint", "RL_thigh_joint", "RR_thigh_joint", "RL_calf_joint", "RR_calf_joint", "RL_ankle_pitch_joint", "RR_ankle_pitch_joint", "RL_ankle_roll_joint", "RR_ankle_roll_joint"]}
    }

    cfg = ROBOT_CONFIGS[args.robot]

    # 检查目录是否存在
    if not os.path.exists(args.isaacsim_dir):
        print(f"错误: Isaac Sim观测量目录不存在: {args.isaacsim_dir}")
        return

    if not os.path.exists(args.mujoco_dir):
        print(f"错误: MuJoCo观测量目录不存在: {args.mujoco_dir}")
        return

    # 加载观测量
    print(f"加载Isaac Sim观测量: {args.isaacsim_dir}")
    print(f"加载MuJoCo观测量: {args.mujoco_dir}")

    isaacsim_obs, mujoco_obs = load_observations(args.isaacsim_dir, args.mujoco_dir, args.frames)

    print(f"找到 {len(isaacsim_obs)} 帧Isaac Sim观测量")
    print(f"找到 {len(mujoco_obs)} 帧MuJoCo观测量")

    if len(isaacsim_obs) == 0 or len(mujoco_obs) == 0:
        print("没有足够的观测量进行对比")
        return

    # 对比观测量
    compare_observations(isaacsim_obs, mujoco_obs, cfg)

if __name__ == "__main__":
    main()
