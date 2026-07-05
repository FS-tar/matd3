import os
import time
import imageio
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from algorithms.replay_buffer_aaai import ReplayBuffer_aaai
from algorithms.maddpg import MADDPG
from algorithms.matd3 import MATD3
from algorithms.matd3_aaai import MATD3_aaai
from algorithms.matd3_aaai_cbf import MATD3_aaai_cbf
import copy
from configs import get_config
from envs.make_env import make_env


class Runner:
    def __init__(self, args):
        self.args = args
        # Create env
        self.env_name = args.env_name
        self.env = make_env(args)
        self.env_evaluate = make_env(args)
        self.args.N = args.agent_num  # The number of agents
        self.args.obs_dim_n = [self.env.observation_space[i].shape[0] for i in range(self.args.N)]  # obs dimensions
        self.args.obs_new_dim_n = [self.env.observation_new_space[i].shape[0] for i in range(self.args.N)]
        self.args.action_dim_n = [self.env.action_space[i].n for i in range(self.args.N)]  # actions dimensions
        print("observation_space=", self.env.observation_space)
        print("obs_dim_n={}".format(self.args.obs_dim_n))
        print("obs_new_dim_n={}".format(self.args.obs_new_dim_n))
        print("action_space=", self.env.action_space)
        print("action_dim_n={}".format(self.args.action_dim_n))
        print("device:", args.device)

        # # Set random seed
        # np.random.seed(0)
        # torch.manual_seed(0)

        # Create N agents
        if self.args.algorithm == "MADDPG":
            print("Algorithm: MADDPG")
            self.agent_n = [MADDPG(args, agent_id) for agent_id in range(args.N)]
        elif self.args.algorithm == "MATD3":
            print("Algorithm: MATD3")
            self.agent_n = [MATD3(args, agent_id) for agent_id in range(args.N)]
        elif self.args.algorithm == "MATD3_aaai":  # 只拆分网络模型
            print("Algorithm: MATD3_aaai")
            self.agent_n = [MATD3_aaai(args, agent_id) for agent_id in range(args.N)]
        elif self.args.algorithm == "MATD3_cbf":  # 嵌入一个CBF的网络
            print(f"Algorithm: {self.args.algorithm}")
            self.agent_n = [MATD3_aaai_cbf(args, agent_id) for agent_id in range(args.N)]
        elif self.args.algorithm == "MATD3_speed":  # 嵌入一个速度约束的网络
            print(f"Algorithm: {self.args.algorithm}")
            self.agent_n = [MATD3_aaai_cbf(args, agent_id) for agent_id in range(args.N)]
        elif self.args.algorithm == "MATD3_angle":  # 嵌入一个探测范围的网络
            print(f"Algorithm: {self.args.algorithm}")
            self.agent_n = [MATD3_aaai_cbf(args, agent_id) for agent_id in range(args.N)]
        else:
            print("Wrong!!!")

        self.replay_buffer = ReplayBuffer_aaai(self.args)

        self.total_steps, self.total_episodes = 0, 0
        self.noise_std = self.args.noise_std_init  # Initialize noise_std
        self.noise_std_decay = (self.args.noise_std_init - self.args.noise_std_min) / self.args.noise_decay_steps

        # Record evaluate data
        self.rewards, self.coverage, self.collision, self.done_steps, self.outRange = [], [], [], [], []

        # path
        self.model_path, self.data_path, self.run_path = None, None, None

        already_model_file = "MATD3_aaai_0710_111114"
        self.load_already_model(already_model_file)

        # tensorboard
        self.writer = None

    def run(self, ):
        # self.evaluate_policy()
        self.create_dir()

        # if args.load_old_model:
        #     self.load_mode(self.args.load_path)
        
        try:   # 使用try-catch的原因：避免因为中断训练而导致数据没有保存
            while self.total_episodes < self.args.max_train_episodes:
                obs_n, cbs_n_new = self.env.reset()
                self.total_episodes += 1
                for _ in range(self.args.episode_limit):
                    # Each agent selects actions based on its own local observations(add noise for exploration)
                    a_n = [agent.choose_action(obs, cbs_new, noise_std=self.noise_std) for agent, obs, cbs_new in
                           zip(self.agent_n, obs_n, cbs_n_new)]
                    action_n, obs_next_n, obs_next_n_new, r_n, done_n, _ = self.env.step(a_n)
                    # 动作奖励相似的的惩罚
                    # r_kl_n = [agent.kl_reward(obs, cbs_new) for agent, obs, cbs_new in
                    #        zip(self.agent_n, obs_n, cbs_n_new)]
       
                    # r_n = [x + y for x, y in zip(r_n, r_kl_n)]
                    # Store the transition
                    self.replay_buffer.store_transition(obs_n, cbs_n_new, action_n, r_n, obs_next_n, obs_next_n_new, done_n)
                    obs_n = obs_next_n
                    cbs_n_new = obs_next_n_new
                    self.total_steps += 1

                    # self.env.render()
                    # time.sleep(0.01)

                    # Decay noise_std
                    if self.args.use_noise_decay:
                        self.noise_std = self.noise_std - self.noise_std_decay \
                            if self.noise_std - self.noise_std_decay > self.args.noise_std_min else self.args.noise_std_min

                    if (self.replay_buffer.current_size > self.args.batch_size and
                            self.total_steps % self.args.train_freq == 0):
                        # Train each agent individually
                        for agent_id in range(self.args.N):
                            self.agent_n[agent_id].train(self.replay_buffer, self.agent_n)

                    if all(done_n):
                        break

                if self.total_episodes % self.args.evaluate_freq == 0:
                    self.evaluate_policy()

                if self.total_episodes % self.args.save_model_freq == 0:
                    self.save_model()

        except KeyboardInterrupt:
            print("\nProgram interrupted by user (KeyboardInterrupt).")
        except Exception as e:
            print(f"An error occurred: {e}")
        finally:
            # 无论是否发生异常，都会执行这个块
            self.save_record_data()
            self.env.close()
            self.env_evaluate.close()

    def evaluate_policy(self):
        for _ in range(self.args.evaluate_nums):
            obs_n, cbs_n_new = self.env_evaluate.reset()
            rew, col, out = 0, 0, 0
            for step in range(self.args.episode_limit):
                a_n = [agent.choose_action(obs, cbs_new, noise_std=0) for agent, obs, cbs_new in 
                       zip(self.agent_n, obs_n, cbs_n_new)]
                _, obs_next_n, obs_next_n_new, r_n, done_n, _ = self.env_evaluate.step(a_n)
                rew += sum(r_n)
                obs_n = obs_next_n
                cbs_n_new = obs_next_n_new
                if self.env_evaluate.world.collision:
                    col += 1
                if self.env_evaluate.world.outRange:
                    out += 1
                if all(done_n) or (step == self.args.episode_limit - 1):
                    self.rewards.append(rew / (step + 1))
                    self.coverage.append(self.env_evaluate.world.coverage_rate)
                    self.collision.append(col / (step + 1))
                    self.outRange.append(out / (step + 1))
                    if self.env_evaluate.world.coverage_rate == 1.0:
                        self.done_steps.append((step + 1))
                    else:
                        self.done_steps.append(self.args.episode_limit)
                    break

        # print record data
        print_freq = self.args.evaluate_nums
        output = format("Episodes: %.1fk, Steps: %d, Rew: %.2f, Cov:%.2f, Col:%.3f, Out: %.3f, States: %d"
                        % (self.total_episodes / 1000, self.total_steps,
                           float(np.mean(self.rewards[-print_freq:])),
                           float(np.mean(self.coverage[-print_freq:])),
                           float(np.mean(self.collision[-print_freq:])),
                           float(np.mean(self.outRange[-print_freq:])),
                           float(np.mean(self.done_steps[-print_freq:])),
                           ))
        print(output)
        with open(self.data_path + '/log.txt', 'a') as f:
            f.write(output + '\n')

        # Create a tensorboard and record data in tensorboard
        self.writer = SummaryWriter(log_dir=self.run_path)
        tags = ["Mean Reward", "Mean Coverage Rate", "Mean Collision Rate", "Mean Out Range Rate", "Mean done steps"]
        self.writer.add_scalar(tags[0], np.mean(self.rewards[-print_freq:]), self.total_steps)
        self.writer.add_scalar(tags[1], np.mean(self.coverage[-print_freq:]), self.total_steps)
        self.writer.add_scalar(tags[2], np.mean(self.collision[-print_freq:]), self.total_steps)
        self.writer.add_scalar(tags[3], np.mean(self.outRange[-print_freq:]), self.total_steps)
        self.writer.add_scalar(tags[4], np.mean(self.done_steps[-print_freq:]), self.total_steps)

    def create_dir(self):
        time_now = time.strftime('%m%d_%H%M%S')
        save_paths = "./results/{}/{}_{}".format(self.env_name, self.args.algorithm, time_now)
        os.makedirs(save_paths, exist_ok=True)

        names = ["/model", "/data_train", "/runs"]
        paths = [self.model_path, self.data_path, self.run_path]
        for i in range(len(names)):
            paths[i] = save_paths + names[i]
            os.makedirs(paths[i], exist_ok=True)

        self.model_path = paths[0]
        self.data_path = paths[1]
        self.run_path = paths[2]

    def save_model(self):
        time_now = time.strftime('%m%d_%H%M%S')
        save_path = os.path.join(self.model_path, "episodes_{:03d}_{}".format(self.total_episodes // 1000,
                                                                              time_now))
        os.makedirs(save_path, exist_ok=True)
        for agent_id in range(self.args.N):
            self.agent_n[agent_id].save_model(save_path, agent_id)
        print('=time:{} episode:{} step:{}  save'.format(time_now, self.total_episodes, self.total_steps))

    def load_mode(self, load_model_path):
        for agent_id in range(self.args.N):
            self.agent_n[agent_id].load_model(load_model_path, agent_id)
        print("load trained model success")
    
    def load_already_model(self, file_name):
        model_path = ("./results/{}/{}/model/episodes_090_0710_214205".format(self.env_name, file_name))
                    #   os.listdir("./results/{}/{}/model/episodes_090_0710_214205".format(self.env_name, file_name)))
        print(model_path)
        for agent_id in range(self.args.N):
            self.agent_n[agent_id].load_already_model(model_path, agent_id)
        print("load trained model success")

    def save_record_data(self):
        names = ["reward.csv", "coverage.csv", "collision.csv", "outRange.csv", "done_steps.csv"]
        datas = [self.rewards, self.coverage, self.collision, self.outRange, self.done_steps]

        for i in range(len(datas)):
            fire_name = self.data_path + "/" + names[i]
            np.savetxt(fire_name, datas[i])

        time_now = time.strftime('%m%d_%H%M%S')
        print('=time:{} episode:{} step:{}  save record data success'.
              format(time_now, self.total_episodes, self.total_steps))

    def display(self, file_name, is_save_gif):
        model_path = ("./results/{}/{}/model/".format(self.env_name, file_name) +
                      os.listdir("./results/{}/{}/model/".format(self.env_name, file_name))[-1])
        print(model_path)
        self.load_mode(model_path)

        time_now = time.strftime('%m%d_%H%M%S')
        gif_path = "./results/{}/{}/gif".format(self.env_name, file_name)
        os.makedirs(gif_path, exist_ok=True)

        save_gif_path = gif_path + "/{}_gif_{}.gif".format(self.env_name, time_now)
        save_agent_path = gif_path + "/agent_trajectory.csv"
        save_poi_path = gif_path + "/poi_position.csv"
        save_obstacle_path = gif_path + "/obstacle_position.csv"

        frames, landmarks, obstacles, path_data, record = [], [], [], [], []

        for poi in self.env_evaluate.landmarks:
            landmarks.append(poi.state.p_pos)
        landmarks = np.array(landmarks)
        np.savetxt(save_poi_path, landmarks, delimiter=',')

        for obst in self.env_evaluate.obstacle:
            pos = obst.state.p_pos
            pos = np.append(pos, obst.size)
            obstacles.append(pos)
        obst_pos = np.array(obstacles)
        np.savetxt(save_obstacle_path, obst_pos, delimiter=",")

        obs_n, obs_n_new = self.env_evaluate.reset()
        rew, col, out, step = 0, 0, 0, 0
        while True:
            if is_save_gif:
                frames.append(self.env_evaluate.render(mode='rgb_array')[0])

                tmp = []
                for ag in self.env_evaluate.agents:
                    tmp.append(np.array([ag.state.p_pos[0], ag.state.p_pos[1], ag.state.p_angle]))
                pos = np.array(tmp).reshape(-1)
                path_data.append(pos)
            else:
                time.sleep(0.1)
                self.env_evaluate.render()

            a_n = [agent.choose_action(obs, obs_new, noise_std=0) for agent, obs, obs_new in zip(self.agent_n, obs_n, obs_n_new)]
            _, obs_next_n, obs_next_n_new, r_n, done_n, _ = self.env_evaluate.step(a_n)
            rew += r_n[0]
            step += 1
            obs_n = obs_next_n
            obs_n_new = obs_next_n_new

            if self.env_evaluate.world.collision:
                col += 1
            if self.env_evaluate.world.outRange:
                out += 1
            if all(done_n):
                if is_save_gif:
                    self.env_evaluate.close()
                    frames = [frames[0]] * 5 + frames
                    frames += [frames[-1]] * 5
                    imageio.mimsave(save_gif_path, frames, 'GIF', duration=0.1)

                    path_data = np.array(path_data)
                    np.savetxt(save_agent_path, path_data, delimiter=",")
                    break
                else:
                    obs_n, obs_n_new = self.env_evaluate.reset()
                    rew, col, out, step = 0, 0, 0, 0

        print("Reward:{}  Coverage:{},  Collision:{}  OutRange:{},  Steps:{}".
              format(rew, self.env_evaluate.world.coverage_rate, col / step, out / step, step))


if __name__ == '__main__':
    parser = get_config()
    args = parser.parse_args()
    runner = Runner(args)

    runner.run()

    # display
    # filename = "MADDPG_1231_171038"
    # filename = "MATD3_aaai_cbf_0711_004038"
    # save_gif = True
    # runner.display(filename, save_gif)

    # tensorboard
    # tensorboard --logdir=results/coverage/MATD3_1231_170819/runs
