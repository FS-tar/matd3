import torch
import torch.nn.functional as F
import numpy as np
import copy
from algorithms.networks import Actor, Critic_MATD3, ActorBase, ActorHead


class MATD3_aaai(object):
    def __init__(self, args, agent_id):
        self.N = args.N
        self.agent_id = agent_id
        self.max_action = args.max_action
        self.action_dim = args.action_dim_n[agent_id]
        self.lr_a = args.lr_a
        self.lr_c = args.lr_c
        self.gamma = args.gamma
        self.tau = args.tau
        self.use_grad_clip = args.use_grad_clip
        self.policy_noise = args.policy_noise
        self.noise_clip = args.noise_clip
        self.policy_update_freq = args.policy_update_freq
        self.actor_pointer = 0
        self.device = args.device
        # Create an individual actor and critic for each agent according to the 'agent_id'
        self.base = ActorBase(args, agent_id).to(args.device)
        self.head = ActorHead(args, agent_id).to(args.device)
        self.critic = Critic_MATD3(args).to(args.device)
        self.base_target = copy.deepcopy(self.base)
        self.head_target = copy.deepcopy(self.head)
        self.critic_target = copy.deepcopy(self.critic)

        self.base_optimizer = torch.optim.Adam(self.base.parameters(), lr=self.lr_a)
        self.head_optimizer = torch.optim.Adam(self.head.parameters(), lr=self.lr_a)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)

    # Each agent selects actions based on its own local observations(add noise for exploration)
    def choose_action(self, obs, obs_new=None, noise_std=0):
        with torch.no_grad():
            # 将obs转换为tensor并移到正确的设备上
            obs = torch.unsqueeze(torch.tensor(obs, dtype=torch.float, device=self.device), 0)
            
            # 修改点: 将原来的 self.actor(obs) 拆分为两步
            # 1. 通过 base 网络提取特征
            feature = self.base(obs)
            # 2. 通过 head 网络得到动作
            a = self.head(feature).cpu().data.numpy().flatten()

            # 后面部分保持不变
            a = (a + np.random.normal(0, noise_std, size=self.action_dim)).clip(-self.max_action, self.max_action)
        return a

    def train(self, replay_buffer, agent_n):
        self.actor_pointer += 1
        sample = replay_buffer.sample()
        batch_obs_n, batch_a_n, batch_r_n, batch_obs_next_n, batch_done_n = sample[:5]

        # Compute target_Q
        with torch.no_grad():
            batch_a_next_n = []
            for i in range(self.N):
                # 修改点: 使用目标网络的 base_target 和 head_target 来生成下一个动作
                # 1. 通过 base_target 提取特征
                obs_next_tensor = batch_obs_next_n[i]
                feature_next = agent_n[i].base_target(obs_next_tensor)
                # 2. 通过 head_target 得到动作
                batch_a_next = agent_n[i].head_target(feature_next)
                
                # 后面部分保持不变 (Trick 1: target policy smoothing)
                noise = (torch.randn_like(batch_a_next) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                batch_a_next = (batch_a_next + noise).clamp(-self.max_action, self.max_action)
                batch_a_next_n.append(batch_a_next)
            
            # Trick 2: clipped double Q-learning (这部分不变)
            Q1_next, Q2_next = self.critic_target(batch_obs_next_n, batch_a_next_n)
            target_Q = batch_r_n[self.agent_id] + self.gamma * (1 - batch_done_n[self.agent_id]) * torch.min(Q1_next, Q2_next)

        # Compute current_Q (这部分不变)
        current_Q1, current_Q2 = self.critic(batch_obs_n, batch_a_n)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        
        # Optimize the critic (这部分不变)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_optimizer.step()

        # Trick 3: delayed policy updates
        if self.actor_pointer % self.policy_update_freq == 0:
            # 修改点: 使用 base 和 head 重新计算当前智能体的动作
            # 1. 通过 base 提取特征
            feature = self.base(batch_obs_n[self.agent_id])
            # 2. 通过 head 得到动作
            batch_a_n[self.agent_id] = self.head(feature)
            
            actor_loss = -self.critic.Q1(batch_obs_n, batch_a_n).mean()
            
            # 修改点: 分别对 base 和 head 进行优化
            # 1. 梯度清零
            self.base_optimizer.zero_grad()
            self.head_optimizer.zero_grad()
            
            # 2. 反向传播
            actor_loss.backward()

            # 3. 梯度裁剪 (对两个网络都进行)
            if self.use_grad_clip:
                torch.nn.utils.clip_grad_norm_(self.base.parameters(), 10.0)
                torch.nn.utils.clip_grad_norm_(self.head.parameters(), 10.0)
            
            # 4. 更新参数
            self.base_optimizer.step()
            self.head_optimizer.step()

            # Softly update the target networks
            # Critic目标网络更新不变
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            # 修改点: 分别更新 base 和 head 的目标网络
            for param, target_param in zip(self.base.parameters(), self.base_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
            for param, target_param in zip(self.head.parameters(), self.head_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save_model(self, save_path, agent_id):
        # 修改点: 分别保存 base 和 head 网络的权重
        # 为了区分，文件名也做了相应修改
        base_path = save_path + "/actor_base_{}.pth".format(agent_id)
        head_path = save_path + "/actor_head_{}.pth".format(agent_id)
        torch.save(self.base.state_dict(), base_path)
        torch.save(self.head.state_dict(), head_path)
        
        # Critic的保存不变
        c_path = save_path + "/critic_{}.pth".format(agent_id)
        torch.save(self.critic.state_dict(), c_path)

    def load_model(self, load_path, agent_id):
        # 修改点: 分别加载 base 和 head 网络的权重
        # 同样，需要修改文件名来匹配 save_model 的逻辑
        base_path = load_path + "/actor_base_{}.pth".format(agent_id)
        head_path = load_path + "/actor_head_{}.pth".format(agent_id)
        
        # 加载 base 及其 target 网络
        self.base.load_state_dict(torch.load(base_path, map_location=self.device, weights_only=True))
        self.base_target.load_state_dict(torch.load(base_path, map_location=self.device, weights_only=True))

        # 加载 head 及其 target 网络
        self.head.load_state_dict(torch.load(head_path, map_location=self.device, weights_only=True))
        self.head_target.load_state_dict(torch.load(head_path, map_location=self.device, weights_only=True))
        
        # Critic的加载不变
        c_path = load_path + "/critic_{}.pth".format(agent_id)
        self.critic.load_state_dict(torch.load(c_path, map_location=self.device, weights_only=True))
        self.critic_target.load_state_dict(torch.load(c_path, map_location=self.device, weights_only=True))
