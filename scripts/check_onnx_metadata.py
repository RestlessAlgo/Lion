#!/usr/bin/env python3
"""提取并对比ONNX模型的metadata信息"""

import sys
import numpy as np

try:
    import onnxruntime
    import onnx
except ImportError:
    try:
        import onnxruntime
        print("Warning: onnx package not found, using onnxruntime only")
        onnx = None
    except ImportError:
        print("Error: onnxruntime package not found. Please install it: pip install onnxruntime")
        sys.exit(1)

def extract_onnx_metadata_onnxruntime(onnx_path):
    """使用onnxruntime提取metadata（如果支持）"""
    try:
        session = onnxruntime.InferenceSession(onnx_path)
        # onnxruntime可能不直接支持metadata提取，需要fallback到onnx
        return None
    except:
        return None

def extract_onnx_metadata(onnx_path):
    """提取ONNX模型的metadata"""
    if onnx is None:
        print("Error: onnx package required for metadata extraction")
        print("Please install: pip install onnx")
        sys.exit(1)
    
    model = onnx.load(onnx_path)
    
    metadata = {}
    for prop in model.metadata_props:
        key = prop.key
        value = prop.value
        metadata[key] = value
    
    return metadata

def parse_array_metadata(value_str):
    """解析数组格式的metadata字符串"""
    try:
        values = [float(x.strip()) for x in value_str.split(",")]
        return np.array(values)
    except:
        return value_str

def main():
    if len(sys.argv) < 2:
        print("Usage: python check_onnx_metadata.py <onnx_file_path>")
        sys.exit(1)
    
    onnx_path = sys.argv[1]
    print(f"Loading ONNX model from: {onnx_path}\n")
    print("=" * 80)
    
    metadata = extract_onnx_metadata(onnx_path)
    
    print("\n=== ONNX Model Metadata ===\n")
    
    # 提取关键信息
    joint_names = None
    default_joint_pos = None
    action_scale = None
    joint_stiffness = None
    joint_damping = None
    
    for key, value in metadata.items():
        if key == "joint_names":
            joint_names = value.split(",")
            print(f"{key}:")
            print(f"  Count: {len(joint_names)}")
            print(f"  First 5: {joint_names[:5]}")
            print(f"  Last 5: {joint_names[-5:]}")
        elif key == "default_joint_pos":
            default_joint_pos = parse_array_metadata(value)
            print(f"\n{key}:")
            print(f"  Shape: {default_joint_pos.shape}")
            print(f"  First 5 values: {default_joint_pos[:5]}")
            print(f"  Last 5 values: {default_joint_pos[-5:]}")
        elif key == "action_scale":
            action_scale = parse_array_metadata(value)
            print(f"\n{key}:")
            print(f"  Shape: {action_scale.shape}")
            print(f"  Min: {action_scale.min():.6f}, Max: {action_scale.max():.6f}, Mean: {action_scale.mean():.6f}")
            print(f"  First 5 values: {action_scale[:5]}")
            print(f"  Last 5 values: {action_scale[-5:]}")
        elif key == "joint_stiffness":
            joint_stiffness = parse_array_metadata(value)
            print(f"\n{key}:")
            print(f"  Shape: {joint_stiffness.shape}")
            print(f"  Min: {joint_stiffness.min():.2f}, Max: {joint_stiffness.max():.2f}, Mean: {joint_stiffness.mean():.2f}")
        elif key == "joint_damping":
            joint_damping = parse_array_metadata(value)
            print(f"\n{key}:")
            print(f"  Shape: {joint_damping.shape}")
            print(f"  Min: {joint_damping.min():.2f}, Max: {joint_damping.max():.2f}, Mean: {joint_damping.mean():.2f}")
        else:
            # 其他metadata，只显示前200个字符
            display_value = value[:200] + "..." if len(value) > 200 else value
            print(f"\n{key}: {display_value}")
    
    print("\n" + "=" * 80)
    print("\n=== Joint Order Summary ===")
    if joint_names:
        print(f"\nTotal joints: {len(joint_names)}")
        print("\nFull joint order:")
        for i, name in enumerate(joint_names):
            print(f"  {i:2d}. {name}")
    
    print("\n" + "=" * 80)
    print("\n=== Action Scale Summary ===")
    if action_scale is not None:
        print(f"\nAction scale statistics:")
        print(f"  Total joints: {len(action_scale)}")
        print(f"  Min: {action_scale.min():.6f}")
        print(f"  Max: {action_scale.max():.6f}")
        print(f"  Mean: {action_scale.mean():.6f}")
        print(f"  Std: {action_scale.std():.6f}")
        
        # 按关节名显示action_scale
        if joint_names and len(joint_names) == len(action_scale):
            print("\nAction scale by joint:")
            for i, (name, scale) in enumerate(zip(joint_names, action_scale)):
                print(f"  {i:2d}. {name:30s}: {scale:.6f}")
    
    return {
        'joint_names': joint_names,
        'default_joint_pos': default_joint_pos,
        'action_scale': action_scale,
        'joint_stiffness': joint_stiffness,
        'joint_damping': joint_damping
    }

if __name__ == "__main__":
    main()
