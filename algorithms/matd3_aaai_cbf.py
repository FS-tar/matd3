import torch
import torch.nn.functional as F
import numpy as np
import copy
# 确保从 networks.py 中导入 ActorMiddle
from algorithms.networks import ActorBase, ActorMiddle, ActorHead, Critic_MATD3

class MATD3_aaai_cbf(object):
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
        # self.kl_rew = args.kl_rew
        # self.max_kl = args.max_kl

        # [MODIFIED] 1. 初始化所有网络
        self.base = ActorBase(args, agent_id).to(args.device)
        self.middle = ActorMiddle(args, agent_id).to(args.device) # 新增
        self.head = ActorHead(args, agent_id).to(args.device)
        self.critic = Critic_MATD3(args).to(args.device)

        self.base_target = copy.deepcopy(self.base)
        self.middle_target = copy.deepcopy(self.middle) # 新增
        self.head_target = copy.deepcopy(self.head)
        self.critic_target = copy.deepcopy(self.critic)

        # [CRUCIAL CHANGE] 2. 冻结 base 和 head 网络的参数
        for param in self.base.parameters():
            param.requires_grad = False
        for param in self.head.parameters():
            param.requires_grad = False
        for param in self.base_target.parameters():
            param.requires_grad = False
        for param in self.head_target.parameters():
            param.requires_grad = False

        # [MODIFIED] 3. 只为需要训练的网络创建优化器
        self.middle_optimizer = torch.optim.Adam(self.middle.parameters(), lr=self.lr_a)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)

    def choose_action(self, obs, obs_new, noise_std):
        """
        [MODIFIED] 增加 obs_new 作为输入
        """
        with torch.no_grad():
            obs = torch.unsqueeze(torch.tensor(obs, dtype=torch.float, device=self.device), 0)
            obs_new = torch.unsqueeze(torch.tensor(obs_new, dtype=torch.float, device=self.device), 0) # 新增
            
            # [MODIFIED] 4. 实现三段式前向传播
            features_base = self.base(obs)
            features_middle = self.middle(features_base, obs_new) # 新增
            a = self.head(features_middle).cpu().data.numpy().flatten() # 修改

            a = (a + np.random.normal(0, noise_std, size=self.action_dim)).clip(-self.max_action, self.max_action)
        return a
    
    # def kl_reward(self, obs, obs_new):
    #     with torch.no_grad():
    #         obs = torch.unsqueeze(torch.tensor(obs, dtype=torch.float, device=self.device), 0)
    #         obs_new = torch.unsqueeze(torch.tensor(obs_new, dtype=torch.float, device=self.device), 0) # 新增
            
    #         # [MODIFIED] 4. 实现三段式前向传播
    #         features_base = self.base(obs)
    #         features_middle = self.middle(features_base, obs_new) # 新增

    #         epsilon = 1e-8
    #         p_base = F.softmax(features_base, dim=-1) + epsilon
    #         p_middle = F.softmax(features_middle, dim=-1) + epsilon

    #         kl_divergence = F.kl_div(p_middle.log(), p_base, reduction='batchmean')

    #         # 变成惩罚，相似度越高，KL值越小
    #         reward = - np.clip(kl_divergence.cpu().data.numpy().flatten(), a_min=None, a_max=self.max_kl)

    #     return reward*self.kl_rew

    def train(self, replay_buffer, agent_n):
        self.actor_pointer += 1
        # [MODIFIED] 5. 从Replay Buffer中采样新的观测数据
        # 您需要确保您的Replay Buffer支持采样这些新数据
        batch_obs_n, batch_a_n, batch_r_n, batch_obs_next_n, batch_done_n, batch_obs_new_n, batch_obs_new_next_n = replay_buffer.sample()

        # Compute target_Q
        with torch.no_grad():
            batch_a_next_n = []
            for i in range(self.N):
                # [MODIFIED] 6. 使用三段式目标网络生成下一个动作
                obs_next_tensor = batch_obs_next_n[i]
                obs_new_next_tensor = batch_obs_new_next_n[i] # 新增
                
                feature_base_next = agent_n[i].base_target(obs_next_tensor)
                feature_middle_next = agent_n[i].middle_target(feature_base_next, obs_new_next_tensor) # 新增
                batch_a_next = agent_n[i].head_target(feature_middle_next) # 修改
                
                noise = (torch.randn_like(batch_a_next) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                batch_a_next = (batch_a_next + noise).clamp(-self.max_action, self.max_action)
                batch_a_next_n.append(batch_a_next)
            
            Q1_next, Q2_next = self.critic_target(batch_obs_next_n, batch_a_next_n)
            target_Q = batch_r_n[self.agent_id] + self.gamma * (1 - batch_done_n[self.agent_id]) * torch.min(Q1_next, Q2_next)

        # Critic的训练部分保持不变
        current_Q1, current_Q2 = self.critic(batch_obs_n, batch_a_n)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_optimizer.step()

        # [MODIFIED] 7. Actor (Middle) 网络更新
        if self.actor_pointer % self.policy_update_freq == 0:
            # 重新计算动作
            obs_tensor = batch_obs_n[self.agent_id]
            obs_new_tensor = batch_obs_new_n[self.agent_id] # 新增
            
            features_base = self.base(obs_tensor)
            features_middle = self.middle(features_base, obs_new_tensor)
            batch_a_n[self.agent_id] = self.head(features_middle)
            
            # 计算Actor Loss
            # backward()时，梯度会流经head和base，但由于它们的requires_grad=False，参数梯度不会被计算和存储
            actor_loss = -self.critic.Q1(batch_obs_n, batch_a_n).mean()
            
            # 只对 middle 网络进行优化
            self.middle_optimizer.zero_grad()
            actor_loss.backward()
            if self.use_grad_clip:
                torch.nn.utils.clip_grad_norm_(self.middle.parameters(), 10.0)
            self.middle_optimizer.step()

            # [MODIFIED] 8. 目标网络软更新 (只更新critic和middle)
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.middle.parameters(), self.middle_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save_model(self, save_path, agent_id):
        # [MODIFIED] 9. 保存所有网络，包括 middle 网络
        base_path = save_path + "/actor_base_{}.pth".format(agent_id)
        middle_path = save_path + "/actor_middle_{}.pth".format(agent_id) # 新增
        head_path = save_path + "/actor_head_{}.pth".format(agent_id)
        torch.save(self.base.state_dict(), base_path)
        torch.save(self.middle.state_dict(), middle_path) # 新增
        torch.save(self.head.state_dict(), head_path)
        
        c_path = save_path + "/critic_{}.pth".format(agent_id)
        torch.save(self.critic.state_dict(), c_path)

    def load_model(self, load_path, agent_id):
        # [MODIFIED] 10. 加载所有网络，包括 middle 网络
        # 假设base和head的权重是预先给定的，你需要从指定路径加载它们
        base_path = load_path + "/actor_base_{}.pth".format(agent_id)
        self.base.load_state_dict(torch.load(base_path, map_location=self.device, weights_only=True))
        self.base_target.load_state_dict(torch.load(base_path, map_location=self.device, weights_only=True))

        head_path = load_path + "/actor_head_{}.pth".format(agent_id)
        self.head.load_state_dict(torch.load(head_path, map_location=self.device, weights_only=True))
        self.head_target.load_state_dict(torch.load(head_path, map_location=self.device, weights_only=True))
        
        # middle 网络和 critic 网络正常加载
        middle_path = load_path + "/actor_middle_{}.pth".format(agent_id)
        self.middle.load_state_dict(torch.load(middle_path, map_location=self.device, weights_only=True))
        self.middle_target.load_state_dict(torch.load(middle_path, map_location=self.device, weights_only=True))
        
        c_path = load_path + "/critic_{}.pth".format(agent_id)
        self.critic.load_state_dict(torch.load(c_path, map_location=self.device, weights_only=True))
        self.critic_target.load_state_dict(torch.load(c_path, map_location=self.device, weights_only=True))

    def load_already_model(self, load_path, agent_id):
        # 加载路径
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