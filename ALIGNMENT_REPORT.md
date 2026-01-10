# 跨平台推理对齐排查报告

## 执行时间
生成时间：基于代码分析

## 一、观测空间 (Observation) 对比

### 1.1 观测向量构成

| 序号 | 观测项 | MuJoCo | Isaac Sim (LionFlatWoEnvCfg) | 维度 | 状态 |
|------|-------|--------|------------------------------|------|------|
| 1 | **command** | ✅ | ✅ | 70 | ✅ 一致 |
| 2 | **motion_anchor_ori_b** | ✅ (名称为motion_ref_ori_b) | ✅ | 6 | ✅ 一致 |
| 3 | **base_ang_vel** | ✅ | ✅ | 3 | ✅ 一致 |
| 4 | **joint_pos** | ✅ | ✅ | 35 | ✅ 一致 |
| 5 | **joint_vel** | ✅ | ✅ | 35 | ✅ 一致 |
| 6 | **actions** | ✅ | ✅ | 35 | ✅ 一致 |

**总维度：184维** ✅ **已对齐**

### 1.2 观测项顺序

**MuJoCo顺序：**
```
[command(70), motion_ref_ori_b(6), base_ang_vel(3), joint_pos(35), joint_vel(35), actions(35)]
```

**Isaac Sim顺序：**
```
[command(70), motion_anchor_ori_b(6), base_ang_vel(3), joint_pos(35), joint_vel(35), actions(35)]
```

✅ **顺序完全一致**

### 1.3 数值处理

| 项目 | MuJoCo | Isaac Sim | 状态 |
|------|--------|-----------|------|
| 四元数格式 | `[w, x, y, z]` | Isaac Lab标准格式 | ⚠️ 需验证 |
| 旋转矩阵提取 | `mat[..., :2].reshape(6)` | `mat[..., :2].reshape(...)` | ✅ 一致 |
| 坐标系 | 机器人基座坐标系 | 机器人基座坐标系 | ✅ 一致 |

## 二、动作空间 (Action) 对比

### 2.1 动作缩放公式

| 平台 | 公式 | 状态 |
|------|------|------|
| MuJoCo | `target_pos = action * action_scale + default_joint_pos` | ✅ |
| Isaac Sim | `target_pos = action * scale + offset` (offset=default_joint_pos) | ✅ |

✅ **公式一致**

### 2.2 action_scale 来源

- **MuJoCo**: 从ONNX模型metadata中读取 `action_scale`
- **Isaac Sim**: 使用 `LION_ACTION_SCALE` 字典，计算公式：`0.25 * effort_limit / stiffness`

⚠️ **需要验证**: action_scale值是否一致

### 2.3 关节顺序映射

**MuJoCo配置中的关节顺序** (35个关节):
```
0.  FL_hip_pitch_joint
1.  FR_hip_pitch_joint
2.  neck_pitch_joint
3.  waist_roll_joint
4.  FL_hip_roll_joint
5.  FR_hip_roll_joint
6.  neck_roll_joint
7.  waist_yaw_joint
8.  FL_thigh_joint
9.  FR_thigh_joint
10. head_pitch_joint
11. waist_pitch_joint
12. FL_calf_joint
13. FR_calf_joint
14. head_roll_joint
15. RL_hip_pitch_joint
16. RR_hip_pitch_joint
17. FL_ankle_pitch_joint
18. FR_ankle_pitch_joint
19. head_yaw_joint
20. RL_hip_roll_joint
21. RR_hip_roll_joint
22. FL_ankle_roll_joint
23. FR_ankle_roll_joint
24. l_eyelash_joint
25. mouth_joint
26. r_eyelash_joint
27. RL_thigh_joint
28. RR_thigh_joint
29. RL_calf_joint
30. RR_calf_joint
31. RL_ankle_pitch_joint
32. RR_ankle_pitch_joint
33. RL_ankle_roll_joint
34. RR_ankle_roll_joint
```

⚠️ **需要验证**: ONNX模型中的关节顺序是否与此一致

## 三、控制频率与物理步长

### 3.1 当前配置对比

| 参数 | MuJoCo (sim2sim.py) | Isaac Sim (TrackingEnvCfg) | 状态 |
|------|---------------------|----------------------------|------|
| **物理步长 (dt)** | `0.003` 秒 | `0.005` 秒 | ⚠️ **不一致** |
| **控制抽取率 (decimation)** | `2` | `4` | ⚠️ **不一致** |
| **仿真频率** | 333.3 Hz | 200 Hz | ⚠️ **不一致** |
| **控制频率** | 166.7 Hz | 50 Hz | ⚠️ **不一致** |
| **控制周期** | 0.006 秒 | 0.020 秒 | ⚠️ **不一致** |

### 3.2 对齐建议

**要将MuJoCo对齐到Isaac Sim的50Hz控制频率，需要修改：**

```python
# 在 sim2sim.py 中修改：
simulation_dt = 0.005      # 从 0.003 改为 0.005
control_decimation = 4     # 从 2 改为 4
```

这样控制频率将是：`1 / (0.005 * 4) = 50 Hz` ✅

## 四、关键发现总结

### ✅ 已确认一致的项目

1. **观测空间维度**: 184维，完全一致
2. **观测项顺序**: 完全一致
3. **动作缩放公式**: 完全一致
4. **旋转矩阵提取方式**: 完全一致

### ⚠️ 需要验证的项目

1. **控制频率**: 当前不一致，需要修改 `sim2sim.py` 中的参数
2. **关节顺序**: 需要从ONNX模型metadata中读取并对比
3. **action_scale值**: 需要对比ONNX metadata与LION_ACTION_SCALE
4. **default_joint_pos**: 需要对比ONNX metadata与URDF初始位置
5. **四元数格式**: 需要验证旋转计算是否一致

## 五、建议的修改步骤

### 步骤1: 对齐控制频率

修改 `scripts/sim2sim.py`:

```python
# 第32-33行
simulation_dt = 0.005      # 修改为 0.005
control_decimation = 4     # 修改为 4
```

### 步骤2: 验证关节顺序

运行 `sim2sim.py` 时会输出ONNX模型中的关节顺序，请：
1. 检查输出的 `joint_names` 顺序
2. 与 `sim2sim.py` 中 `ROBOT_CONFIGS["lion"]["joint_names"]` 对比
3. 如果不一致，需要更新配置或添加重映射逻辑

### 步骤3: 验证action_scale

1. 从ONNX模型metadata中读取 `action_scale`
2. 计算Isaac Sim的 `LION_ACTION_SCALE` 值
3. 按关节顺序对比，确保值一致

### 步骤4: 验证默认关节位置

1. 从ONNX模型metadata中读取 `default_joint_pos`
2. 与URDF/配置中的初始关节位置对比
3. 确保顺序和值都一致

## 六、验证脚本

已创建验证脚本：`scripts/verify_alignment.py`

运行方式：
```bash
python3 scripts/verify_alignment.py
```

## 七、下一步行动

1. ✅ 修改控制频率参数（如果还未修改）
2. ⚠️ 运行 `sim2sim.py` 提取ONNX模型metadata
3. ⚠️ 对比关节顺序、action_scale、default_joint_pos
4. ⚠️ 如果发现不一致，修改相应配置或代码

---

**注意**: 本报告基于代码静态分析生成，实际运行时可能还需要验证数值计算的细节。

