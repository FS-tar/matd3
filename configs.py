import argparse
import math
import torch

device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "1"):
        return True
    if value.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def get_config():
    parser = argparse.ArgumentParser("reinforcement learning experiments for multi-agent environments")
    _get_train_config(parser)
    _get_env_config(parser)
    _get_reward_config(parser)
    _get_algorithm_config(parser)
    return parser


def _get_train_config(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("train parameters")
    group.add_argument("--max_train_episodes", type=int, default=int(1e5),
                       help=" Maximum number of training episodes")
    group.add_argument("--episode_limit", type=int, default=180, help="Maximum number of steps per episode")
    group.add_argument("--evaluate_freq", type=int, default=200,
                       help="Evaluate the policy every 'evaluate_freq' episodes")
    group.add_argument("--evaluate_nums", type=int, default=50, help="Evaluate times")
    group.add_argument("--train_freq", type=int, default=50, help="Evaluate every '~' steps")
    group.add_argument("--save_model_freq", type=int, default=10000
                       , help="save model every '~' episodes")
    group.add_argument("--load_old_model", type=str2bool, default=False, help="whether load trained model")
    group.add_argument("--load_path", type=str, help="whether load trained 6model",
                       default="results/coverage/MATD3_aaai_0710_111114/model/episodes_080_0710_204651")
    group.add_argument("--parallel_rollout", type=str2bool, default=True,
                       help="whether collect environment rollouts with worker processes")
    group.add_argument("--num_workers", type=int, default=8,
                       help="number of parallel rollout worker processes")
    group.add_argument("--rollout_chunk_size", type=int, default=16,
                       help="number of transitions buffered before batch insertion")
    group.add_argument("--async_sampling", type=str2bool, default=False,
                       help="whether use asynchronous rollout workers")
    group.add_argument("--num_env_workers", type=int, default=None,
                       help="number of asynchronous environment sampler workers")
    group.add_argument("--worker_torch_threads", type=int, default=1,
                       help="torch threads used by each sampler worker")
    group.add_argument("--torch_threads", type=int, default=0,
                       help="torch threads used by the main training process; 0 keeps torch default")
    group.add_argument("--sampler_chunk_size", type=int, default=64,
                       help="number of transitions a sampler worker sends per queue item")
    group.add_argument("--sampler_queue_size", type=int, default=64,
                       help="maximum number of queued sampler chunks")
    group.add_argument("--policy_sync_interval", type=int, default=500,
                       help="main-process env steps between policy syncs to sampler workers")
    group.add_argument("--async_get_timeout", type=float, default=30.0,
                       help="seconds to wait for an asynchronous sampler chunk")
    group.add_argument("--max_train_steps", type=int, default=int(1e7),
                       help="Maximum number of environment steps for step-based training")
    group.add_argument("--constraint_train_steps", type=int, default=int(1e7),
                       help="Maximum environment steps for each constraint stage in MAPPO curriculum runs")
    group.add_argument("--eval_freq_steps", type=int, default=200000,
                       help="Evaluate the policy every this many environment steps")
    group.add_argument("--save_model_freq_steps", type=int, default=1000000,
                       help="Save the model every this many environment steps")
    group.add_argument("--rollout_length", type=int, default=256,
                       help="On-policy rollout length collected by each worker")

def _get_env_config(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("env parameters")
    group.add_argument("--env_name", type=str, default="coverage", help="environment name")
    group.add_argument("--scenario_name", type=str, default="coverage_0", help="scenario name")
    group.add_argument("--env_range", type=int, default=1, help="environment range")

    # agent
    group.add_argument("--agent_num", type=int, default=4, help="number of agents")
    group.add_argument("--r_comm", type=float, default=0.4, help="communication radius")
    # ********************** 修改覆盖角度和覆盖半径 **************************
    group.add_argument("--angle_cover", type=float, default=120, help="agent coverage angle:120")
    group.add_argument("--r_cover", type=float, default=0.3, help="coverage radius:0.3")
    # **********************************************************************
    group.add_argument("--max_speed", type=float, default=0.5, help="maximum linear speed")
    group.add_argument("--min_speed", type=float, default=0.1, help="minimum linear speed")
    group.add_argument(
        "--speed_limit_ratio", type=float, default=0.3,
        help="speed-constraint limit as a fraction of max_speed")
    group.add_argument(
        "--angular_speed_limit_ratio", type=float, default=0.3,
        help="speed-constraint angular-rate limit as a fraction of max_angle_speed")
    # ********************** 智能体角速度 ***********************************
    group.add_argument("--max_angle_speed", type=float, default=0.5 * math.pi, help="maximum angular speed:0.5")
    # **********************************************************************
    group.add_argument("--observation_type", type=int, default=1,help="1: Voronoi-based observation; 2: traditional stacked observation")
    
    # obstacle parameters
    # ********************** 修改障碍物数量 ***********************************
    group.add_argument("--obstacle_num", type=int, default=3, help="number of obstacle")
    # ************************************************************************
    group.add_argument("--obstacle_size_small", type=float, default=0.04, help="obstacle size of small")
    group.add_argument("--obstacle_size_large", type=float, default=0.08, help="obstacle size of large")
    group.add_argument("--transmittance", type=float, default=0.0, help="obstacle transmittance,""在这里设置是对所有障碍物统一进行设置")
    group.add_argument("--collision_flag", type=str2bool, default=False, help="碰撞之后覆盖的点不计算在内")

    # poi target parameters
    group.add_argument("--poi_num", type=int, default=20, help="number of pois")
    group.add_argument("--poi_m_energy", type=int, default=3, help="poi max energy")

    # CBF
    group.add_argument("--safe_control", type=str2bool, default=False, help="adopt the CBF")
    group.add_argument("--border_CBF", type=str2bool, default=False, help="adopt the CBF")


def _get_reward_config(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("reward parameters")
    group.add_argument("--rew_cover", type=int, default=50, help="单位覆盖奖励")
    group.add_argument("--rew_done", type=int, default=1000, help="全部覆盖的一次性奖励")
    group.add_argument("--rew_collision", type=int, default=-20, help="碰撞惩罚-20")
    group.add_argument("--rew_out", type=int, default=-100, help="出界惩罚")
    # group.add_argument("--kl_rew", type=int, default=0.1, help="KL奖励系数")
    # group.add_argument("--max_kl", type=int, default=2, help="限制的最大KL")
    group.add_argument("--rew_out_speed", type=int, default=-10, help="每项速度违规惩罚")


def _get_algorithm_config(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("algorithm parameters")
    group.add_argument("--algorithm", type=str, default="MATD3_aaai", help="MATD3_angle、MATD3_speed、MATD3_cbf、MATD3_aaai or MADDPG or MATD3")
    # Constraint-bank v1 is task-aware: exactly one of these predeclared task
    # identifiers must be supplied whenever *_aaai_bank is selected.  Keep the
    # default as None so a missing task cannot silently become angle.
    group.add_argument(
        "--constraint_task", type=str, choices=("angle", "range", "speed", "cbf"),
        default=None,
        help="known active constraint task for MAPPO_aaai_bank/SPO_aaai_bank")
    group.add_argument(
        "--constraint_bank_path", type=str, default=None,
        help="path to the self-contained constraint-bank checkpoint")
    group.add_argument(
        "--constraint_embedding_dim", type=int, default=64,
        help="fixed embedding width used by every constraint-bank slot")
    group.add_argument(
        "--constraint_max_obstacles", type=int, default=3,
        help="fixed obstacle slots for the v1 CBF constraint-bank encoder")
    group.add_argument(
        "--overwrite_constraint_slot", type=str2bool, default=False,
        help="allow replacing an existing constraint-bank task slot")
    group.add_argument(
        "--constraint_bank_mode", type=str, choices=("train", "eval", "resume"),
        default="train",
        help="create a fresh task slot, evaluate an existing slot, or resume it")
    group.add_argument("--device", default=device, help="torch device")
    group.add_argument("--max_action", type=float, default=1.0, help="Max action")
    group.add_argument("--buffer_size", type=int, default=int(1e6), help="The capacity of the replay buffer")
    group.add_argument("--batch_size", type=int, default=1024, help="Batch size")
    group.add_argument("--hidden_dim", type=int, default=128,
                       help="The number of neurons in hidden layers of the neural network")
    group.add_argument("--actor_output_gain", type=float, default=0.01,
                       help="Output layer initialization gain for MAPPO actor")
    group.add_argument("--noise_std_init", type=float, default=0.2, help="The std of Gaussian noise for exploration")
    group.add_argument("--noise_std_min", type=float, default=0.05, help="The std of Gaussian noise for exploration")
    group.add_argument("--noise_decay_steps", type=float, default=5e6,
                       help="How many steps before the noise_std decays to the minimum")
    group.add_argument("--use_noise_decay", type=str2bool, default=True, help="Whether to decay the noise_std")
    group.add_argument("--lr_a", type=float, default=5e-4, help="Learning rate of actor")
    group.add_argument("--lr_c", type=float, default=5e-4, help="Learning rate of critic")
    group.add_argument("--constraint_log_std_lr", type=float, default=5e-4,
                       help="Learning rate of MAPPO log_std during constraint adaptation")
    group.add_argument("--gamma", type=float, default=0.95, help="Discount factor")
    group.add_argument("--tau", type=float, default=0.01, help="Softly update the target network")
    group.add_argument("--use_orthogonal_init", type=str2bool, default=True, help="Orthogonal initialization")
    group.add_argument("--use_grad_clip", type=str2bool, default=True, help="Gradient clip")
    # --------------------------------------MATD3--------------------------------------------------------------------
    group.add_argument("--policy_noise", type=float, default=0.2, help="Target policy smoothing")
    group.add_argument("--noise_clip", type=float, default=0.2, help="Clip noise")
    group.add_argument("--policy_update_freq", type=int, default=2, help="The frequency of policy updates")
    # --------------------------------------MAPPO--------------------------------------------------------------------
    group.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda")
    group.add_argument("--ppo_epochs", type=int, default=5, help="PPO update epochs per rollout")
    group.add_argument("--mini_batch_size", type=int, default=2048, help="PPO mini-batch size")
    group.add_argument("--clip_coef", type=float, default=0.2, help="PPO clipping coefficient")
    group.add_argument("--spo_epsilon", type=float, default=0.2,
                       help="SPO probability-ratio trust-region coefficient")
    group.add_argument("--entropy_coef", type=float, default=0.01, help="Entropy loss coefficient")
    group.add_argument("--value_coef", type=float, default=0.5, help="Value loss coefficient")
    group.add_argument("--use_value_clip", type=str2bool, default=True, help="Whether to clip PPO value updates")
    group.add_argument("--value_clip_coef", type=float, default=0.2, help="PPO value clipping coefficient")
    group.add_argument("--max_grad_norm", type=float, default=0.5, help="Maximum gradient norm")
