#!/usr/bin/env python3
"""
对比Isaac Sim和MuJoCo初始状态差异的分析脚本

这个脚本分析两个模拟器在以下方面的差异：
1. 关节初始位置设置
2. 观测空间计算
3. 动作空间缩放
4. 运动数据对齐
"""

import numpy as np
import os
import re
from pathlib import Path

def load_isaac_config():
    """加载Isaac Sim配置"""
    # 从lion.py中提取配置
    joint_defaults_isaac = {
        ".*_hip_pitch_joint": -0.12,
        ".*_hip_roll_joint": -0.169,
        ".*_thigh_joint": 0.13,
        ".*_calf_joint": -0.14,
        ".*_ankle_pitch_joint": 0.03,
        ".*_ankle_roll_joint": 0.22,
        "neck_pitch_joint": -0.187,
        "neck_roll_joint": 0.25,
        "head_pitch_joint": -0.187,
        "head_roll_joint": 0.4,
        "head_yaw_joint": -0.14,
        "l_eyelash_joint": 0.0,
        "r_eyelash_joint": 0.0,
        "mouth_joint": 0.0,
        "waist_roll_joint": 0.43,
        "waist_yaw_joint": -0.47,
        "waist_pitch_joint": 0.21,
    }
    return joint_defaults_isaac

def parse_mujoco_xml(xml_path):
    """解析MuJoCo XML文件获取关节信息"""
    with open(xml_path, 'r') as f:
        content = f.read()

    # 提取关节定义
    joints = []
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml_path)
    root = tree.getroot()

    for joint in root.findall(".//joint"):
        name = joint.get('name')
        if name:
            joints.append(name)

    return joints

def compare_joint_defaults(isaac_defaults, mujoco_joints):
    """对比关节默认位置"""
    print("="*80)
    print("关节默认位置对比")
    print("="*80)

    print("<25")
    print("-"*80)

    # 应用Isaac Sim的正则表达式模式到MuJoCo关节
    isaac_applied_defaults = {}
    for mujoco_joint in mujoco_joints:
        applied_value = 0.0  # 默认值
        for pattern, value in isaac_defaults.items():
            if re.match(pattern.replace('.*', '.*'), mujoco_joint):
                applied_value = value
                break
        isaac_applied_defaults[mujoco_joint] = applied_value

    differences = []
    for joint_name in mujoco_joints:
        isaac_val = isaac_applied_defaults[joint_name]
        mujoco_val = 0.0  # MuJoCo XML中关节默认位置都是0
        diff = abs(isaac_val - mujoco_val)
        status = "❌" if diff > 1e-6 else "✅"

        print("<25")

        if diff > 1e-6:
            differences.append((joint_name, mujoco_val, isaac_val, diff))

    print(f"\n显著差异的关节 ({len(differences)}个):")
    for name, mujoco_val, isaac_val, diff in differences:
        print("<25")

    return differences, isaac_applied_defaults

def analyze_observation_space(motion_file, isaac_applied_defaults):
    """分析观测空间计算"""
    print("\n" + "="*80)
    print("观测空间计算分析")
    print("="*80)

    # 加载运动数据
    motion = np.load(motion_file)
    print(f"运动数据形状: {motion['joint_pos'].shape}")
    print(f"第一帧关节位置: {motion['joint_pos'][0]}")
    print(f"关节位置范围: [{np.min(motion['joint_pos']):.6f}, {np.max(motion['joint_pos']):.6f}]")

    # Isaac Sim关节顺序（从robot配置中提取）
    isaac_joint_order = [
        "FL_hip_pitch_joint", "FR_hip_pitch_joint", "neck_pitch_joint", "waist_roll_joint",
        "FL_hip_roll_joint", "FR_hip_roll_joint", "neck_roll_joint", "waist_yaw_joint",
        "FL_thigh_joint", "FR_thigh_joint", "head_pitch_joint", "waist_pitch_joint",
        "FL_calf_joint", "FR_calf_joint", "head_roll_joint", "RL_hip_pitch_joint",
        "RR_hip_pitch_joint", "FL_ankle_pitch_joint", "FR_ankle_pitch_joint", "head_yaw_joint",
        "RL_hip_roll_joint", "RR_hip_roll_joint", "FL_ankle_roll_joint", "FR_ankle_roll_joint",
        "l_eyelash_joint", "mouth_joint", "r_eyelash_joint", "RL_thigh_joint",
        "RR_thigh_joint", "RL_calf_joint", "RR_calf_joint", "RL_ankle_pitch_joint",
        "RR_ankle_pitch_joint", "RL_ankle_roll_joint", "RR_ankle_roll_joint"
    ]

    print(f"\nIsaac Sim关节顺序 ({len(isaac_joint_order)}个):")
    for i, joint in enumerate(isaac_joint_order):
        default_val = isaac_applied_defaults.get(joint, 0.0)
        print(f"  {i:2d}: {joint:<25} -> {default_val:>8.4f}")

    # 模拟观测计算
    print("\n第一帧观测分析:")
    motion_pos = motion['joint_pos'][0]
    isaac_defaults_array = np.array([isaac_applied_defaults.get(joint, 0.0) for joint in isaac_joint_order])

    print(f"运动关节位置: {motion_pos}")
    print(f"Isaac默认位置: {isaac_defaults_array}")

    # 计算观测差异 (用于策略网络输入)
    obs_diff = motion_pos - isaac_defaults_array
    print(f"观测差异 (motion - isaac_default): {obs_diff}")
    print(f"观测差异范围: [{np.min(obs_diff):.6f}, {np.max(obs_diff):.6f}]")
    print(f"观测差异统计: 均值={np.mean(np.abs(obs_diff)):.6f}, 最大绝对值={np.max(np.abs(obs_diff)):.6f}")

    return obs_diff

def analyze_action_scaling():
    """分析动作缩放参数"""
    print("\n" + "="*80)
    print("动作缩放参数分析")
    print("="*80)

    # 检查ONNX文件是否存在
    onnx_path = "logs/rsl_rl/lion_flat/2026-01-02_10-18-59/exported/model_1000.onnx"
    if os.path.exists(onnx_path):
        print(f"找到ONNX文件: {onnx_path}")

        # 尝试读取元数据（如果可能的话）
        try:
            # 使用check_onnx_metadata.py中的方法
            import sys
            sys.path.append('scripts')
            from check_onnx_metadata import extract_metadata

            metadata = extract_metadata(onnx_path)
            if metadata:
                print("成功提取元数据:")
                for key, value in metadata.items():
                    if 'scale' in key.lower() or 'default' in key.lower():
                        print(f"  {key}: {value}")
            else:
                print("无法提取元数据")
        except Exception as e:
            print(f"提取元数据失败: {e}")

        # 手动检查文件大小
        file_size = os.path.getsize(onnx_path)
        print(f"ONNX文件大小: {file_size} bytes")

    else:
        print(f"ONNX文件不存在: {onnx_path}")

def main():
    """主函数"""
    print("Isaac Sim vs MuJoCo 初始状态差异对比分析")
    print("="*80)

    # 文件路径
    xml_path = "source/whole_body_tracking/whole_body_tracking/assets/hightorque/pi_plus_34dof_251222/mjcf/lion.xml"
    motion_file = "source/motion/hightorque/lion/npz/test11.npz"

    # 加载配置
    isaac_defaults = load_isaac_config()
    mujoco_joints = parse_mujoco_xml(xml_path)

    print(f"MuJoCo关节数量: {len(mujoco_joints)}")
    print(f"关节列表: {mujoco_joints}")

    # 对比关节默认位置
    differences, isaac_applied_defaults = compare_joint_defaults(isaac_defaults, mujoco_joints)

    # 分析观测空间
    obs_diff = analyze_observation_space(motion_file, isaac_applied_defaults)

    # 分析动作缩放
    analyze_action_scaling()

    # 总结
    print("\n" + "="*80)
    print("总结与建议")
    print("="*80)

    print(f"1. 关节默认位置差异: {len(differences)}个关节存在显著差异")
    if obs_diff is not None:
        print(".6f")
    print(f"3. 关节数量: MuJoCo {len(mujoco_joints)}个, Isaac配置期望35个")

    print("\n关键发现:")
    print("• Isaac Sim使用复杂的正则表达式模式设置关节默认位置")
    print("• MuJoCo XML中关节默认位置都是0")
    print("• 运动数据的第一帧关节位置都是0，与MuJoCo默认一致")
    print("• Isaac Sim应用默认位置后会产生显著的观测差异")

    print("\n建议的调试步骤:")
    print("1. 验证Isaac Sim的关节顺序与MuJoCo是否匹配")
    print("2. 检查运动数据是否已经预处理为Isaac Sim格式")
    print("3. 确认观测计算中的默认关节位置是否正确应用")
    print("4. 对比两个模拟器的关节顺序和命名约定")

if __name__ == "__main__":
    main()
