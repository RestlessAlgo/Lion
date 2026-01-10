from __future__ import annotations

import re
import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]


def _get_joint_indexes(command: MotionCommand, joint_names: list[str] | None) -> list[int]:
    """根据正则表达式模式获取匹配的关节索引"""
    if joint_names is None:
        return list(range(len(command.robot.joint_names)))
    
    indexes = []
    for i, joint_name in enumerate(command.robot.joint_names):
        for pattern in joint_names:
            if re.match(pattern, joint_name):
                indexes.append(i)
                break
    return indexes


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    reward = torch.exp(-error / std**2)
    # 动态奖励门控：只有当 anchor_conditions_good 为 True 时才产生跟踪奖励
    return reward * command.anchor_conditions_good.float()


def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    reward = torch.exp(-error / std**2)
    # 动态奖励门控：只有当 anchor_conditions_good 为 True 时才产生跟踪奖励
    return reward * command.anchor_conditions_good.float()


def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), dim=-1
    )
    reward = torch.exp(-error.mean(-1) / std**2)
    # 动态奖励门控：只有当 anchor_conditions_good 为 True 时才产生跟踪奖励
    return reward * command.anchor_conditions_good.float()


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_relative_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    )
    reward = torch.exp(-error.mean(-1) / std**2)
    # 动态奖励门控：只有当 anchor_conditions_good 为 True 时才产生跟踪奖励
    return reward * command.anchor_conditions_good.float()


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), dim=-1
    )
    reward = torch.exp(-error.mean(-1) / std**2)
    # 动态奖励门控：只有当 anchor_conditions_good 为 True 时才产生跟踪奖励
    return reward * command.anchor_conditions_good.float()


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]), dim=-1
    )
    reward = torch.exp(-error.mean(-1) / std**2)
    # 动态奖励门控：只有当 anchor_conditions_good 为 True 时才产生跟踪奖励
    return reward * command.anchor_conditions_good.float()


def motion_joint_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, joint_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    # 根据关节名称模式过滤关节索引
    joint_indexes = _get_joint_indexes(command, joint_names)
    # 计算当前机器人关节位置与参考动作关节位置的平方差
    error = torch.sum(
        torch.square(command.joint_pos[:, joint_indexes] - command.robot_joint_pos[:, joint_indexes]), dim=-1
    )
    reward = torch.exp(-error / std**2)
    # 动态奖励门控：只有当 anchor_conditions_good 为 True 时才产生跟踪奖励
    return reward * command.anchor_conditions_good.float()


def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt, env.physics_dt)[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward
