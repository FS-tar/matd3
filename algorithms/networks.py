import torch
import torch.nn as nn
import torch.nn.functional as F


def orthogonal_init(layer, gain=1.0):
    for name, param in layer.named_parameters():
        if 'bias' in name:
            nn.init.constant_(param, 0)
        elif 'weight' in name:
            nn.init.orthogonal_(param, gain=gain)


# Different agents have different observation dimensions and action dimensions, so we need to use 'agent_id' to
# distinguish them
class Actor(nn.Module):
    def __init__(self, args, agent_id):
        super(Actor, self).__init__()
        self.max_action = args.max_action
        self.device = args.device
        self.fc1 = nn.Linear(args.obs_dim_n[agent_id], args.hidden_dim).to(args.device)
        self.fc2 = nn.Linear(args.hidden_dim, args.hidden_dim).to(args.device)
        self.fc3 = nn.Linear(args.hidden_dim, args.action_dim_n[agent_id]).to(args.device)
        if args.use_orthogonal_init:
            # print("------use_orthogonal_init------")
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.fc3)

    def forward(self, x):
        x = x.to(self.device)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        a = self.max_action * torch.tanh(self.fc3(x))
        return a

class ActorBase(nn.Module):
    def __init__(self, args, agent_id):
        super(ActorBase, self).__init__()
        self.device = args.device
        self.fc1 = nn.Linear(args.obs_dim_n[agent_id], args.hidden_dim).to(args.device)
        self.fc2 = nn.Linear(args.hidden_dim, args.hidden_dim).to(args.device)
        if args.use_orthogonal_init:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)

    def forward(self, x):
        x = x.to(self.device)
        x = F.relu(self.fc1(x))
        features = F.relu(self.fc2(x))
        return features

class ActorMiddle(nn.Module):
    def __init__(self, args, agent_id):
        super(ActorMiddle, self).__init__()
        self.device = args.device

        # 计算合并后特征的维度
        # 来自 Base 的特征维度 + 新观测的维度
        concatenated_dim = args.hidden_dim + args.obs_new_dim_n[agent_id]

        # 定义两层全连接网络
        # 第一层: 将合并后的特征映射到隐藏层
        self.fc_middle1 = nn.Linear(concatenated_dim, args.hidden_dim).to(args.device)
        # 第二层: 保持维度，为 Head 网络准备输出
        self.fc_middle2 = nn.Linear(args.hidden_dim, args.hidden_dim).to(args.device)

        if args.use_orthogonal_init:
            orthogonal_init(self.fc_middle1)
            orthogonal_init(self.fc_middle2)

    def forward(self, features_from_base, obs_new):
        """
        接收两个输入:
        - features_from_base: 来自 ActorBase 的特征张量
        - obs_new: 新的观测数据张量
        """
        # 确保输入都在正确的设备上
        features_from_base = features_from_base.to(self.device)
        obs_new = obs_new.to(self.device)

        # 1. 沿特征维度（最后一个维度）合并两个输入
        x = torch.cat([features_from_base, obs_new], dim=-1)
        
        # 2. 通过两层网络处理
        x = F.relu(self.fc_middle1(x))
        features_for_head = F.relu(self.fc_middle2(x))
        
        return features_for_head

class ActorHead(nn.Module):
    def __init__(self, args, agent_id):
        super(ActorHead, self).__init__()
        self.max_action = args.max_action
        self.device = args.device
        self.fc3 = nn.Linear(args.hidden_dim, args.action_dim_n[agent_id]).to(args.device)
        if args.use_orthogonal_init:
            orthogonal_init(self.fc3)

    def forward(self, features):
        a = self.max_action * torch.tanh(self.fc3(features))
        return a

class Critic_MADDPG(nn.Module):
    def __init__(self, args):
        super(Critic_MADDPG, self).__init__()
        self.fc1 = nn.Linear(sum(args.obs_dim_n) + sum(args.action_dim_n), args.hidden_dim).to(args.device)
        self.fc2 = nn.Linear(args.hidden_dim, args.hidden_dim).to(args.device)
        self.fc3 = nn.Linear(args.hidden_dim, 1).to(args.device)
        if args.use_orthogonal_init:
            # print("------use_orthogonal_init------")
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.fc3)

    def forward(self, s, a):
        s = torch.cat(s, dim=1)
        a = torch.cat(a, dim=1)
        s_a = torch.cat([s, a], dim=1)

        q = F.relu(self.fc1(s_a))
        q = F.relu(self.fc2(q))
        q = self.fc3(q)
        return q


class Critic_MATD3(nn.Module):
    def __init__(self, args):
        super(Critic_MATD3, self).__init__()
        self.fc1 = nn.Linear(sum(args.obs_dim_n) + sum(args.action_dim_n), args.hidden_dim).to(args.device)
        self.fc2 = nn.Linear(args.hidden_dim, args.hidden_dim).to(args.device)
        self.fc3 = nn.Linear(args.hidden_dim, 1).to(args.device)

        self.fc4 = nn.Linear(sum(args.obs_dim_n) + sum(args.action_dim_n), args.hidden_dim).to(args.device)
        self.fc5 = nn.Linear(args.hidden_dim, args.hidden_dim).to(args.device)
        self.fc6 = nn.Linear(args.hidden_dim, 1).to(args.device)
        if args.use_orthogonal_init:
            # print("------use_orthogonal_init------")
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.fc3)
            orthogonal_init(self.fc4)
            orthogonal_init(self.fc5)
            orthogonal_init(self.fc6)

    def forward(self, s, a):
        s = torch.cat(s, dim=1)
        a = torch.cat(a, dim=1)
        s_a = torch.cat([s, a], dim=1)

        q1 = F.relu(self.fc1(s_a))
        q1 = F.relu(self.fc2(q1))
        q1 = self.fc3(q1)

        q2 = F.relu(self.fc4(s_a))
        q2 = F.relu(self.fc5(q2))
        q2 = self.fc6(q2)
        return q1, q2

    def Q1(self, s, a):
        s = torch.cat(s, dim=1)
        a = torch.cat(a, dim=1)
        s_a = torch.cat([s, a], dim=1)
        q1 = F.relu(self.fc1(s_a))
        q1 = F.relu(self.fc2(q1))
        q1 = self.fc3(q1)

        return q1
