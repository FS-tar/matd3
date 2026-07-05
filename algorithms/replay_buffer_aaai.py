import torch
import numpy as np


class ReplayBuffer_aaai(object):
    def __init__(self, args):
        self.N = args.N  # The number of agents
        self.device = args.device
        self.buffer_size = args.buffer_size
        self.batch_size = args.batch_size
        self.count = 0
        self.current_size = 0
        
        # 原有的缓冲区
        self.buffer_obs_n, self.buffer_a_n, self.buffer_r_n, self.buffer_s_next_n, self.buffer_done_n = [], [], [], [], []
        # [NEW] 为新的观测数据创建缓冲区
        self.buffer_obs_new_n, self.buffer_obs_new_next_n = [], []

        for agent_id in range(self.N):
            # 初始化原有缓冲区
            self.buffer_obs_n.append(np.empty((self.buffer_size, args.obs_dim_n[agent_id])))
            self.buffer_a_n.append(np.empty((self.buffer_size, args.action_dim_n[agent_id])))
            self.buffer_r_n.append(np.empty((self.buffer_size, 1)))
            self.buffer_s_next_n.append(np.empty((self.buffer_size, args.obs_dim_n[agent_id])))
            self.buffer_done_n.append(np.empty((self.buffer_size, 1)))
            
            # [NEW] 初始化新的观测数据缓冲区
            # 确保你的 args 中有 obs_new_dim_n 这个参数
            self.buffer_obs_new_n.append(np.empty((self.buffer_size, args.obs_new_dim_n[agent_id])))
            self.buffer_obs_new_next_n.append(np.empty((self.buffer_size, args.obs_new_dim_n[agent_id])))

    def store_transition(self, obs_n, obs_new_n, a_n, r_n, obs_next_n, obs_new_next_n, done_n):
        """
        [MODIFIED] 函数签名已更新，以接收新的观测数据
        """
        for agent_id in range(self.N):
            self.buffer_obs_n[agent_id][self.count] = obs_n[agent_id]
            self.buffer_a_n[agent_id][self.count] = a_n[agent_id]
            self.buffer_r_n[agent_id][self.count] = r_n[agent_id]
            self.buffer_s_next_n[agent_id][self.count] = obs_next_n[agent_id]
            self.buffer_done_n[agent_id][self.count] = done_n[agent_id]
            
            # [NEW] 存储新的观测数据
            self.buffer_obs_new_n[agent_id][self.count] = obs_new_n[agent_id]
            self.buffer_obs_new_next_n[agent_id][self.count] = obs_new_next_n[agent_id]
            
        self.count = (self.count + 1) % self.buffer_size  # When the 'count' reaches max_size, it will be reset to 0.
        self.current_size = min(self.current_size + 1, self.buffer_size)

    def store_transitions(self, transitions):
        for transition in transitions:
            self.store_transition(*transition)

    def sample(self, ):
        index = np.random.choice(self.current_size, size=self.batch_size, replace=False)
        
        # 原有的批次列表
        batch_obs_n, batch_a_n, batch_r_n, batch_obs_next_n, batch_done_n = [], [], [], [], []
        # [NEW] 为新的观测数据创建批次列表
        batch_obs_new_n, batch_obs_new_next_n = [], []

        for agent_id in range(self.N):
            # 采样原有数据
            batch_obs_n.append(torch.tensor(self.buffer_obs_n[agent_id][index], dtype=torch.float).to(self.device))
            batch_a_n.append(torch.tensor(self.buffer_a_n[agent_id][index], dtype=torch.float).to(self.device))
            batch_r_n.append(torch.tensor(self.buffer_r_n[agent_id][index], dtype=torch.float).to(self.device))
            batch_obs_next_n.append(torch.tensor(self.buffer_s_next_n[agent_id][index], dtype=torch.float).to(self.device))
            batch_done_n.append(torch.tensor(self.buffer_done_n[agent_id][index], dtype=torch.float).to(self.device))
            
            # [NEW] 采样新的观测数据
            batch_obs_new_n.append(torch.tensor(self.buffer_obs_new_n[agent_id][index], dtype=torch.float).to(self.device))
            batch_obs_new_next_n.append(torch.tensor(self.buffer_obs_new_next_n[agent_id][index], dtype=torch.float).to(self.device))

        # [MODIFIED] 返回所有批次，包括新的观测数据
        return batch_obs_n, batch_a_n, batch_r_n, batch_obs_next_n, batch_done_n, batch_obs_new_n, batch_obs_new_next_n