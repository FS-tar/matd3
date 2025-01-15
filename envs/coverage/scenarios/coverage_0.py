# Programed by Z.Zhao
# 考虑连通保持的覆盖场景
import math
import operator

import numpy as np

from envs.coverage.utils import Vector2D, normalize_angle, time_cost
from envs.coverage.CoverageWorld import CoverageWorld
from envs.coverage.core import Agent, Landmark, Obstacle
from envs.coverage.scenario import BaseScenario


class Scenario(BaseScenario):
    def __init__(self, arglist=None):
        self.arglist = arglist

        self.num_pois = arglist.poi_num
        self.num_obstacle = arglist.obstacle_num

        self.num_agents = arglist.agent_num
        self.m_energy = self.arglist.poi_m_energy
        self.max_speed = self.arglist.max_speed
        self.min_speed = self.arglist.min_speed
        self.max_angle_speed = self.arglist.max_angle_speed
        self.r_cover = self.arglist.r_cover
        self.r_comm = self.arglist.r_comm
        self.angle_cover = self.arglist.angle_cover
        self.observation_type = self.arglist.observation_type

        self.env_range = self.arglist.env_range
        self.pos_agents = [[[x, x], [x, -x], [-x, -x], [-x, x]] for x in [0.45 * self.r_comm]][0]

        self.size = 0.015 * self.env_range
        self.buffer_size = 4 * self.size  # 碰撞buffer

        self.rew_cover = self.arglist.rew_cover  # 每单位能量覆盖奖励
        self.rew_done = self.arglist.rew_done
        self.rew_collision = self.arglist.rew_collision
        self.rew_out = self.arglist.rew_out

    def make_world(self):
        world = CoverageWorld()
        world.collaborative = True
        world.env_range = self.env_range
        world.buffer_size = self.buffer_size
        world.arglist = self.arglist

        world.agents = [Agent() for _ in range(self.num_agents)]  # 代表UAV, size为覆盖面积
        world.landmarks = [Landmark() for _ in range(self.num_pois)]  # 代表待覆盖的POI
        world.obstacles = [Obstacle() for _ in range(self.num_obstacle)]
        for i, agent in enumerate(world.agents):
            agent.name = "agent_%d" % i
            agent.collide = False  # 智能体之间不会发生碰撞
            agent.silent = True  # 能够进行通信
            agent.size = self.size
            agent.r_cover = self.arglist.r_cover
            agent.r_comm = self.r_comm
            agent.angle_cover = self.angle_cover
            agent.max_speed = self.max_speed
            agent.min_speed = self.min_speed
            agent.max_angle_speed = self.max_angle_speed  # 一个时间片最大偏转36°，dt 0.1
            agent.target_id = -1
            agent.alive = True
        for i, landmark in enumerate(world.landmarks):
            landmark.name = "poi_%d" % i
            landmark.collide = False
            landmark.movable = False
            landmark.size = self.size
            landmark.m_energy = self.m_energy  # 待覆盖次数
            landmark.label = -1
        for i, obstacle in enumerate(world.obstacles):
            obstacle.name = "obstacle_%d" % i
            obstacle.transmittance = self.arglist.transmittance
            obstacle.collide = False
            obstacle.movable = False
            obstacle.size = self.size

        self.reset_world(world)
        return world

    def reset_world(self, world):
        world.solve_flag = False
        for i, agent in enumerate(world.agents):
            agent.color = np.array([0.05, 0.15, 0.05])
            agent.cover_color = np.array([0.05, 0.25, 0.05])
            agent.comm_color = np.array([0.05, 0.35, 0.05])
            agent.comm_color = np.array([0.05, 0.35, 0.05])
            agent.state.p_pos = np.array(self.pos_agents[i])
            agent.state.p_vel = np.array([self.min_speed, 0])  # 控制率为三维
            agent.state.p_angle = np.random.uniform(-180, 180)
            agent.poi_info = np.zeros((6, 4))
            agent.alive = True

        # 产生不重叠的障碍物位置
        obstacle_pos = self.generate_obstacle()
        for i, obstacle in enumerate(world.obstacles):
            obstacle.color = np.array([0.5, 0.16, 0.16])
            obstacle.size = obstacle_pos[i][2]
            obstacle.state.p_pos = obstacle_pos[i][0:2]
            obstacle.state.p_vel = np.zeros(world.dim_p)

        for i, landmark in enumerate(world.landmarks):
            landmark.color = np.array([0.25, 0.25, 0.25])
            landmark.state.p_vel = np.zeros(world.dim_p)
            landmark.energy = 0.0
            landmark.consume = 0.0
            landmark.done, landmark.just = False, False  # done用于判断单点是否完成覆盖，just用于判断完成覆盖会是否给已经赋予过奖励

        # 随机生成点的位置和角度，避开障碍区域
        generated = 0
        while generated < self.num_pois:
            random_pos = np.random.uniform(-0.8 * self.env_range, 0.8 * self.env_range, (1, 2))

            for i, obstacle in enumerate(world.obstacles):
                dis = np.linalg.norm(obstacle.state.p_pos - random_pos[0])
                # 位于障碍物区域内
                if dis < obstacle.size + self.env_range * 0.01:
                    continue

            world.landmarks[generated].state.p_pos = random_pos[0]
            world.landmarks[generated].state.p_angle = np.random.uniform(-180, 180)
            generated += 1

    def reward(self, agent, world):
        rew = 0.0
        for poi in world.landmarks:
            if not poi.done:
                # costs = [np.linalg.norm(ag.state.p_pos - poi.state.p_pos) for ag in world.agents]
                costs = [time_cost(ag, poi, world.obstacles) for ag in world.agents]
                rew -= min(costs)
            elif poi.just:
                poi.just = False
                rew += self.rew_cover * poi.consume
                poi.consume = 0.0

        # 全部覆盖完成
        if all([poi.done for poi in world.landmarks]):
            rew += self.arglist.rew_done

        # 出界惩罚
        for ag in world.agents:
            abs_pos = np.abs(ag.state.p_pos)
            rew += np.sum(abs_pos[abs_pos > 1] - 1) * self.rew_out  # 对出界部分的长度进行计算
            if (abs_pos > 1.0 * self.env_range).any():
                rew += self.rew_out

        # 因碰撞而死的惩罚
        # for ag in world.agents:
        #     if not ag.alive:
        #         rew += self.rew_collision

        # 智能体间的碰撞惩罚
        for i, ag in enumerate(world.agents):
            for j, ag2 in enumerate(world.agents):
                if i < j:
                    dist = np.linalg.norm(ag.state.p_pos - ag2.state.p_pos)
                    if dist < 2 * ag.size + self.buffer_size:
                        rew += self.rew_collision

        # 智能体和障碍物的碰撞惩罚
        for ag in world.agents:
            for obstacle in world.obstacles:
                dis = np.linalg.norm(ag.state.p_pos - obstacle.state.p_pos)
                if dis < obstacle.size + ag.size + self.buffer_size:
                    rew += self.rew_collision

        return rew

    def observation(self, agent, world):
        # 邻居的观测
        info_agents = []
        for other in world.agents:
            if other is agent:
                continue
            info_agents.append(other.state.p_pos - agent.state.p_pos)
            info_agents.append([normalize_angle(other.state.p_angle - agent.state.p_angle)])

        # 障碍物的观测
        info_obstacle = []
        for obst in world.obstacles:
            info_obstacle.append(obst.state.p_pos - agent.state.p_pos)
            info_obstacle.append([obst.size])

        # 目标点的观测
        info_pois = []
        if self.observation_type == 1:
            info_pois = agent.poi_info.tolist()
        elif self.observation_type == 2:
            for poi in world.landmarks:
                info_pois.append(poi.state.p_pos - agent.state.p_pos)
                info_pois.append([max(poi.m_energy - poi.energy, 0)])

        return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + [[agent.state.p_angle]] +
                              info_agents + info_obstacle + info_pois)

    def done(self, agent, world):
        for ag in world.agents:
            abs_pos = np.abs(ag.state.p_pos)
            # p_pos是二维的，abs_pos也是二维的，如果其中超过1.5.则越界
            if (abs_pos > 1.5).any():
                return True
        return all(not ag.alive for ag in world.agents) or all([poi.done for poi in world.landmarks])

    def generate_obstacle(self):
        """产生不重叠的障碍物"""
        while True:
            flag = True
            # 产生随机的位置和大小
            pos = np.random.uniform(-self.env_range * 0.8, self.env_range * 0.8, (self.num_obstacle, 2))
            size = np.random.uniform(self.env_range * self.arglist.obstacle_size_small, self.env_range *
                                     self.arglist.obstacle_size_large, (self.num_obstacle, 1))
            # 验证产生的随机位置和大小是否满足条件:任意两个障碍物不重叠
            for i in range(self.num_obstacle):
                for ag_pos in self.pos_agents:
                    dis = np.linalg.norm(np.array(pos[i] - ag_pos))
                    if dis <= size[i][0] + 2 * self.size + self.env_range * 0.15:
                        flag = False
                        break
                for j in range(i + 1, self.num_obstacle):
                    dis = np.linalg.norm(np.array(pos[i]) - np.array(pos[j]))
                    if dis <= size[i][0] + size[j][0] + self.env_range * 0.3:
                        flag = False
                        break
            if flag:
                obstacle_pos = np.concatenate((np.array(pos), np.array(size)), axis=1)
                return obstacle_pos
