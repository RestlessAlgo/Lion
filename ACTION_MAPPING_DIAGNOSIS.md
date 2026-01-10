# 动作映射逻辑诊断报告

## 问题描述

同一策略模型在 MuJoCo 和 Isaac Sim 下的推理输出量级不一致：
- **MuJoCo 端**: 原始输出 `policy(obs)` 在 `[-21, 29]` 之间，最终关节值出现 `1.9 rad (100°+)` 的超物理限位值
- **Isaac Sim 端**: 原始输出在 `[-5, 5]` 之间，最终关节值在 `0.1-0.3 rad` 之间，表现正常

## 诊断结果

### 1. 动作映射公式验证 ✅

**MuJoCo 端公式**（第 871 行）:
```python
target_dof_pos_seq = action * action_scale + joint_pos_array_seq
```

**Isaac Sim 端公式**:
```python
target_pos = action * action_scale + default_joint_pos
```

**结论**: ✅ **公式一致**，都是 `a_final = a_raw * scale + offset`

**不存在以下错误**:
- ❌ `a_final = (a_raw + offset) * scale` （错误公式）
- ❌ 重复乘以 scale 的情况

### 2. 可能的问题根源

#### 问题 A: 策略网络输出范围异常 ⚠️

**现象**: MuJoCo 端原始输出 `[-21, 29]`，远超预期的 `[-1, 1]` 范围

**可能原因**:
1. **ONNX 模型导出时缺少 Tanh 激活函数**
   - 如果策略网络训练时输出层有 Tanh，但导出时被移除
   - 会导致输出范围从 `[-1, 1]` 变为未归一化的 logits（可能很大）

2. **ONNX 模型使用了错误的输出节点**
   - 可能选择了 Tanh 之前的节点作为输出
   - 而不是 Tanh 之后的最终输出

**验证方法**:
- 代码已添加 ONNX 模型结构检查（第 413-462 行）
- 运行时会自动检测输出层是否包含 Tanh 激活函数
- 如果输出超出 `[-1, 1]` 范围，会显示警告

**修复建议**:
1. 检查 ONNX 模型导出配置，确保包含 Tanh 层
2. 验证导出时使用的输出节点名称是否正确
3. 如果模型确实没有 Tanh，需要确认训练时的输出范围

#### 问题 B: action_scale 值不一致 ⚠️

**Isaac Sim 计算公式**:
```python
action_scale = 0.25 * effort_limit / stiffness
```

**MuJoCo 端**: 从 ONNX 模型 metadata 中读取

**可能问题**:
- ONNX 中的 `action_scale` 与 Isaac Sim 计算的值不一致
- 如果 `action_scale` 值过大，即使原始输出正常，最终值也会过大

**验证方法**:
- 代码已添加 `action_scale` 统计信息输出（第 635-660 行）
- 检查 `action_scale` 是否在合理范围内（通常 `0.01 ~ 0.5`）
- 如果发现 `action_scale > 1.0`，会显示警告

**修复建议**:
1. 对比 ONNX metadata 中的 `action_scale` 与 Isaac Sim 的 `LION_ACTION_SCALE`
2. 确保导出 ONNX 时使用的 `action_scale` 与训练时一致
3. 验证计算公式: `0.25 * effort_limit / stiffness`

#### 问题 C: 观察值归一化不一致 ⚠️

**MuJoCo 端**（第 338 行）:
```python
obs[offset:offset + num_actions] = qpos_seq - joint_pos_array_seq
```

**Isaac Sim 端**:
```python
joint_pos = joint_pos_rel  # joint_pos - default_joint_pos
```

**可能问题**:
- 如果观察值不一致，策略网络会输出不同的 action
- 即使映射公式正确，输入不同也会导致输出不同

**验证方法**:
- 代码已添加关节位置归一化检查（第 888-920 行）
- 会对比 `obs` 中的 `joint_pos_rel` 与计算值 `qpos_seq - joint_pos_array_seq`
- 检查归一化后的关节位置是否在合理范围内（通常 `±1 rad` 以内）

**修复建议**:
1. 确保 `joint_pos_array_seq`（默认关节位置）与 Isaac Sim 的 `default_joint_pos` 一致
2. 验证关节顺序是否匹配
3. 检查是否有数值精度问题

### 3. 诊断工具增强

代码已添加以下诊断功能:

1. **ONNX 模型结构检查**:
   - 自动检测输出层是否包含 Tanh 激活函数
   - 追踪数据流路径，确认 Tanh 是否在输出路径上

2. **action_scale 验证**:
   - 输出统计信息（最小值、最大值、平均值、标准差）
   - 检查是否在合理范围内
   - 显示前 10 个关节的 `action_scale` 值

3. **策略网络输出诊断**:
   - 检查原始输出范围
   - 如果超出 `[-1, 1]`，显示警告
   - 显示前 5 个关节的详细计算过程

4. **最终关节值验证**:
   - 检查最终关节位置是否在合理范围内（通常 `±2 rad` 以内）
   - 如果超出范围，显示警告和可能原因

5. **观察值归一化验证**:
   - 对比 `obs` 中的值与计算值
   - 检查归一化后的关节位置范围

## 排查步骤

### 步骤 1: 运行诊断

运行 sim2sim.py，查看前三帧的详细输出:

```bash
python scripts/sim2sim.py --robot lion \
  --motion_file <motion_file> \
  --xml_path <xml_path> \
  --policy_path <policy_path>
```

### 步骤 2: 检查关键输出

1. **ONNX 模型结构检查**:
   - 查看是否包含 Tanh 激活函数
   - 如果输出超出 `[-1, 1]`，说明可能缺少 Tanh

2. **action_scale 统计**:
   - 检查 `action_scale` 的最小值、最大值
   - 如果 `action_scale > 1.0`，说明值过大

3. **策略网络原始输出**:
   - 查看输出范围 `[min, max]`
   - 如果不在 `[-1, 1]`，说明模型输出异常

4. **最终关节值**:
   - 查看最终关节位置范围
   - 如果超出 `±2 rad`，说明存在问题

### 步骤 3: 对比 Isaac Sim

在 Isaac Sim 端运行相同检查，对比:
- `action_scale` 值
- 策略网络原始输出范围
- 观察值（特别是 `joint_pos_rel`）

### 步骤 4: 修复建议

根据诊断结果:

1. **如果策略网络输出范围异常**:
   - 重新导出 ONNX 模型，确保包含 Tanh 层
   - 或确认训练时的输出范围

2. **如果 action_scale 不一致**:
   - 检查 ONNX metadata 中的 `action_scale`
   - 确保与 Isaac Sim 的 `LION_ACTION_SCALE` 一致

3. **如果观察值不一致**:
   - 检查 `default_joint_pos` 是否一致
   - 验证关节顺序是否匹配

## 代码修改说明

### 新增诊断功能位置

1. **ONNX 模型结构检查** (第 413-462 行):
   - 增强的 Tanh 检测逻辑
   - 数据流路径追踪

2. **action_scale 验证** (第 635-660 行):
   - 统计信息输出
   - 合理性检查

3. **策略网络输出诊断** (第 920-995 行):
   - 输出范围检查
   - 详细计算过程显示

4. **观察值归一化验证** (第 888-920 行):
   - 归一化值对比
   - 范围检查

## 预期结果

修复后，应该看到:
- ✅ 策略网络原始输出在 `[-1, 1]` 范围内（如果有 Tanh）
- ✅ `action_scale` 值在合理范围内（`0.01 ~ 0.5`）
- ✅ 最终关节值在合理范围内（`±2 rad` 以内）
- ✅ 观察值归一化正确

如果所有检查都通过，但仍有问题，可能需要:
- 检查策略网络训练时的配置
- 验证 ONNX 模型导出过程
- 对比训练环境与推理环境的差异

