"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to the motion file.")
# parser.add_argument("--motion_file", type=str, required=True, help="Path to the motion file.")
# parser.add_argument("--resume_path", type=str, required=True, help="Path to the trained model checkpoint.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import pathlib
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    # if args_cli.wandb_path:
    #     import wandb
    #
    #     run_path = args_cli.wandb_path
    #
    #     api = wandb.Api()
    #     if "model" in args_cli.wandb_path:
    #         run_path = "/".join(args_cli.wandb_path.split("/")[:-1])
    #     wandb_run = api.run(run_path)
    #     # loop over files in the run
    #     files = [file.name for file in wandb_run.files() if "model" in file.name]
    #     # files are all model_xxx.pt find the largest filename
    #     if "model" in args_cli.wandb_path:
    #         file = args_cli.wandb_path.split("/")[-1]
    #     else:
    #         file = max(files, key=lambda x: int(x.split("_")[1].split(".")[0]))
    #
    #     wandb_file = wandb_run.file(str(file))
    #     wandb_file.download("./logs/rsl_rl/temp", replace=True)
    #
    #     print(f"[INFO]: Loading model checkpoint from: {run_path}/{file}")
    #     resume_path = f"./logs/rsl_rl/temp/{file}"
    #
    #     if args_cli.motion_file is not None:
    #         print(f"[INFO]: Using motion file from CLI: {args_cli.motion_file}")
    #         env_cfg.commands.motion.motion_file = args_cli.motion_file
    #
    #     art = next((a for a in wandb_run.used_artifacts() if a.type == "motions"), None)
    #     if art is None:
    #         print("[WARN] No model artifact found in the run.")
    #     else:
    #         env_cfg.commands.motion.motion_file = str(pathlib.Path(art.download()) / "motion.npz")
    # env_cfg.commands.motion.motion_file = "/home/wenconggan/whole_body_tracking/motion/chars.npz"
    # resume_path = "/home/wenconggan/whole_body_tracking/logs/rsl_rl/x2_flat/2025-09-01_11-17-33/model_4000.pt"

    if args_cli.motion_file is not None:
        env_cfg.commands.motion.motion_file = args_cli.motion_file

    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = None
    if agent_cfg.load_checkpoint is not None:
        potential_path = agent_cfg.load_checkpoint
        if os.path.isabs(potential_path) or os.sep in potential_path:
            if os.path.isfile(potential_path):
                resume_path = os.path.abspath(potential_path)
            else:
                raise FileNotFoundError(f"Checkpoint file not found: {potential_path}")

    if resume_path is None:
        run_dir_expr = agent_cfg.load_run if isinstance(agent_cfg.load_run, str) and len(agent_cfg.load_run) > 0 else ".*"
        checkpoint_expr = (
            agent_cfg.load_checkpoint if (isinstance(agent_cfg.load_checkpoint, str) and os.sep not in agent_cfg.load_checkpoint)
            else ".*"
        )
        resume_path = get_checkpoint_path(log_root_path, run_dir_expr, checkpoint_expr)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    log_dir = os.path.dirname(resume_path)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    exported_policy_name = resume_path.split('/')[-1]
    exported_onnx_name = exported_policy_name.replace('.pt', '.onnx')

    export_motion_policy_as_onnx(
        env.unwrapped,
        ppo_runner.alg.policy,
        normalizer=ppo_runner.obs_normalizer,
        path=export_model_dir,
        filename=exported_onnx_name,
    )
    attach_onnx_metadata(env.unwrapped, args_cli.wandb_path if args_cli.wandb_path else "none", export_model_dir,exported_onnx_name)
    # reset environment
    obs, _ = env.get_observations()
    timestep = 0
    frame_count = 0  # 用于跟踪帧数，只打印前三帧
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            
            # 打印前三帧的推理输出信息
            if frame_count < 3:
                print(f"\n{'='*80}")
                print(f"帧 {frame_count} - 推理输出信息 (actions):")
                print(f"{'='*80}")
                print(f"  [注意] 以下打印的是policy(obs)的原始输出，尚未经过action_scale映射")
                if isinstance(actions, dict):
                    for key, value in actions.items():
                        if isinstance(value, torch.Tensor):
                            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
                        else:
                            print(f"  {key}: {type(value)} = {value}")
                elif isinstance(actions, torch.Tensor):
                    print(f"  actions shape: {actions.shape}, dtype: {actions.dtype}")
                    # 只打印第一个环境的actions（如果有多环境）
                    action_first_env = actions[0] if actions.dim() > 1 and actions.shape[0] > 1 else actions
                    action_first_env_flat = action_first_env.flatten().cpu()
                    action_list = action_first_env_flat.tolist()
                    print(f"  actions原始输出值 (按顺序): {action_list}")
                    print(f"  actions首位值: {action_list[0]:.6f}")
                    
                    # 检查输出范围
                    action_min = action_first_env_flat.min().item()
                    action_max = action_first_env_flat.max().item()
                    action_mean = action_first_env_flat.mean().item()
                    action_std = action_first_env_flat.std().item()
                    print(f"\n  [关键诊断] 策略网络原始输出统计:")
                    print(f"    最小值: {action_min:.6f}")
                    print(f"    最大值: {action_max:.6f}")
                    print(f"    平均值: {action_mean:.6f}")
                    print(f"    标准差: {action_std:.6f}")
                    print(f"    范围: [{action_min:.6f}, {action_max:.6f}]")
                    
                    # 检查是否在预期范围内（如果有Tanh，应该在[-1, 1]）
                    if action_min < -1.1 or action_max > 1.1:
                        print(f"    ⚠️ 警告: 输出超出[-1, 1]范围！")
                        print(f"    可能原因: ONNX模型输出层缺少Tanh激活函数")
                        print(f"    建议: 检查ONNX模型导出时是否包含Tanh层")
                    else:
                        print(f"    ✓ 输出在[-1, 1]范围内（符合Tanh激活）")
                else:
                    print(f"  actions type: {type(actions)}, value: {actions}")
                    # 如果不是Tensor，初始化变量以避免后续错误
                    action_min = None
                    action_max = None
                
                # 获取action_scale和offset
                try:
                    action_term = env.unwrapped.action_manager.get_term("joint_pos")
                    action_scale = action_term._scale[0].cpu()  # 获取第一个环境的scale
                    action_offset = action_term._offset[0].cpu()  # 获取第一个环境的offset
                    
                    print(f"\n  Action缩放系数 (action_scale):")
                    print(f"    shape: {action_scale.shape}")
                    print(f"    值 (按顺序): {action_scale.tolist()}")
                    print(f"    最小值: {action_scale.min().item():.6f}")
                    print(f"    最大值: {action_scale.max().item():.6f}")
                    print(f"    平均值: {action_scale.mean().item():.6f}")
                    
                    # 计算最终赋予关节的action值: action * scale + offset
                    if isinstance(actions, torch.Tensor):
                        # 只处理第一个环境（如果有多环境）
                        action_first_env = actions[0] if actions.dim() > 1 and actions.shape[0] > 1 else actions
                        action_first_env_cpu = action_first_env.cpu() if action_first_env.is_cuda else action_first_env
                        final_joint_actions = action_first_env_cpu.flatten() * action_scale + action_offset
                        print(f"\n  最终赋予关节的action值 (action * scale + offset):")
                        print(f"    shape: {final_joint_actions.shape}")
                        print(f"    值 (按顺序): {final_joint_actions.tolist()}")
                        
                        # 检查最终关节值是否在合理范围内
                        final_min = final_joint_actions.min().item()
                        final_max = final_joint_actions.max().item()
                        print(f"\n  [关键诊断] 最终关节位置统计:")
                        print(f"    最小值: {final_min:.6f} rad ({torch.rad2deg(torch.tensor(final_min)).item():.2f}°)")
                        print(f"    最大值: {final_max:.6f} rad ({torch.rad2deg(torch.tensor(final_max)).item():.2f}°)")
                        print(f"    范围: [{final_min:.6f}, {final_max:.6f}] rad")
                        
                        # 检查是否有超限值（通常关节角度不应超过 ±2 rad ≈ ±115°）
                        if abs(final_min) > 2.0 or abs(final_max) > 2.0:
                            print(f"    ⚠️ 警告: 最终关节值超出合理范围（±2 rad）！")
                            print(f"    可能原因:")
                            print(f"      1. action_scale 值过大")
                            if action_min is not None and action_max is not None:
                                print(f"      2. 策略网络原始输出范围异常（当前: [{action_min:.2f}, {action_max:.2f}]）")
                            print(f"      3. action_scale 与策略网络训练时不一致")
                        
                        # 显示前5个关节的详细计算过程
                        print(f"\n  [详细计算] 前5个关节的计算过程:")
                        print(f"    索引 | 关节名 | 原始action | action_scale | default_pos | 最终值(rad) | 最终值(度)")
                        print(f"    " + "-" * 80)
                        try:
                            joint_names = env.unwrapped.scene["robot"].data.joint_names
                            for i in range(min(5, len(joint_names), len(action_first_env_cpu.flatten()))):
                                joint_name = joint_names[i] if i < len(joint_names) else f"joint_{i}"
                                raw_act = action_first_env_cpu.flatten()[i].item()
                                scale = action_scale[i].item()
                                default_pos = action_offset[i].item()
                                final_val = final_joint_actions[i].item()
                                print(f"    {i:3d}  | {joint_name:20s} | {raw_act:10.6f} | {scale:12.6f} | {default_pos:11.6f} | {final_val:12.6f} | {torch.rad2deg(torch.tensor(final_val)).item():10.2f}")
                        except Exception as e:
                            print(f"    无法获取关节名称: {e}")
                        
                        # 获取关节名称
                        try:
                            joint_names = env.unwrapped.scene["robot"].data.joint_names
                            print(f"\n  关节名称 (按顺序):")
                            print(f"    {joint_names}")
                        except:
                            pass
                except Exception as e:
                    print(f"  无法获取action_scale和最终关节值: {e}")
                
                print(f"{'='*80}\n")
            
            # env stepping
            obs, _, _, _ = env.step(actions)
            frame_count += 1
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()