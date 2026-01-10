#!/usr/bin/env python3
"""
简单的策略网络调试脚本
用于验证ONNX模型的推理和action输出
"""

import argparse
import numpy as np
try:
    import onnx
    import onnxruntime
    ONNX_AVAILABLE = True
except ImportError:
    print("警告: onnx/onnxruntime不可用，仅显示元数据")
    ONNX_AVAILABLE = False

def debug_policy_inference(policy_path, robot_config, motion_file=None):
    """调试策略网络推理"""

    # 加载模型和元数据
    print("加载ONNX模型...")
    model = onnx.load(policy_path)
    props = {p.key: p.value for p in model.metadata_props}

    joint_seq = props["joint_names"].split(",")
    default_pos_seq = np.array([float(x) for x in props["default_joint_pos"].split(",")])
    stiffness = np.array([float(x) for x in props["joint_stiffness"].split(",")])
    damping = np.array([float(x) for x in props["joint_damping"].split(",")])
    scale = np.array([float(x) for x in props["action_scale"].split(",")])

    print(f"模型关节数: {len(joint_seq)}")
    print(f"Action Scale范围: {np.min(scale):.4f} - {np.max(scale):.4f}")

    # 创建推理会话
    policy = onnxruntime.InferenceSession(policy_path)

    # 测试不同的观测输入
    obs_size = len(joint_seq) * 4 + 6 + 3  # motion(2*35) + ori(6) + omega(3) + q_diff(35) + v(35) + action_buffer(35)
    print(f"期望观测大小: {obs_size}")

    # 测试零输入
    print("\n=== 测试零输入 ===")
    obs_zero = np.zeros(obs_size, dtype=np.float32)
    act_zero = policy.run(['actions'], {'obs': obs_zero.reshape(1, -1), 'time_step': np.array([[0]], dtype=np.float32)})[0][0]
    print(f"零输入Action: mean={np.mean(act_zero):.4f}, std={np.std(act_zero):.4f}, max={np.max(np.abs(act_zero)):.4f}")
    print(f"零输入缩放后: mean={np.mean(act_zero*scale):.4f}, max={np.max(np.abs(act_zero*scale)):.4f}")

    # 测试随机输入
    print("\n=== 测试随机输入 ===")
    for i in range(3):
        obs_rand = np.random.randn(obs_size).astype(np.float32) * 0.1  # 小随机噪声
        act_rand = policy.run(['actions'], {'obs': obs_rand.reshape(1, -1), 'time_step': np.array([[i]], dtype=np.float32)})[0][0]
        print(f"随机输入{i+1}: mean={np.mean(act_rand):.4f}, std={np.std(act_rand):.4f}, max={np.max(np.abs(act_rand)):.4f}")
        scaled = act_rand * scale
        print(f"  缩放后: mean={np.mean(scaled):.4f}, max={np.max(np.abs(scaled)):.4f}")

    # 如果有motion文件，测试真实数据
    if motion_file:
        print(f"\n=== 测试真实motion数据 ({motion_file}) ===")
        motion = np.load(motion_file)
        print(f"Motion数据形状: {motion['joint_pos'].shape}")

        for frame_idx in [0, 1, 2, 10]:  # 测试前几个帧
            if frame_idx >= len(motion['joint_pos']):
                break

            # 构建观测 (简化版)
            motion_in = np.concatenate([motion["joint_pos"][frame_idx], motion["joint_vel"][frame_idx]])
            # 模拟其他观测
            ori_6d = np.zeros(6, dtype=np.float32)
            omega = np.zeros(3, dtype=np.float32)
            joint_diff = np.zeros(len(joint_seq), dtype=np.float32)
            joint_vel = np.zeros(len(joint_seq), dtype=np.float32)
            action_buffer = np.zeros(len(joint_seq), dtype=np.float32)

            obs = np.concatenate([motion_in, ori_6d, omega, joint_diff, joint_vel, action_buffer]).astype(np.float32)

            act = policy.run(['actions'], {'obs': obs.reshape(1, -1), 'time_step': np.array([[frame_idx]], dtype=np.float32)})[0][0]
            scaled = act * scale

            print(f"帧{frame_idx}: raw_mean={np.mean(act):.4f}, raw_max={np.max(np.abs(act)):.4f}")
            print(f"  缩放后: scaled_mean={np.mean(scaled):.4f}, scaled_max={np.max(np.abs(scaled)):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_path", required=True, help="ONNX策略模型路径")
    parser.add_argument("--robot", choices=["hi", "pi_plus", "lion"], required=True)
    parser.add_argument("--motion_file", help="可选的motion文件用于测试真实数据")
    args = parser.parse_args()

    debug_policy_inference(args.policy_path, args.robot, args.motion_file)
