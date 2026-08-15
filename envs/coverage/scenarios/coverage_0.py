# Programed by Z.Zhao
# 考虑连通保持的覆盖场景
import math
import operator

import numpy as np

from envs.coverage.utils import Vector2D, normalize_angle, safe_cost, sort_obstacles
from envs.coverage.CoverageWorld import (
    CoverageWorld,
    angular_speed_limit,
    is_constraint_algorithm,
    speed_limit,
)
from envs.coverage.core import Agent, Landmark, Obstacle
from envs.coverage.scenario import BaseScenario


pos_obs = np.array([
    [[-0.22, -0.64, 0.061], [0.73, -0.28, 0.078], [-0.68, -0.63, 0.042], [0.29, 0.74, 0.067], [-0.67, -0.11, 0.073], [-0.71, 0.36, 0.054]],
    [[0.73, -0.17, 0.072], [0.51,0.70, 0.076], [-0.74, 0.16, 0.042], [-0.38, -0.43, 0.052], [0.018, 0.70, 0.045], [-0.71,  0.73, 0.056]],
    [[-0.48, 0.02, 0.061], [0.53, -0.75, 0.065], [-0.03, 0.41, 0.056], [0.21, 0.78, 0.056], [-0.70, -0.54, 0.075], [-0.28, -0.79, 0.064]],
    [[-0.50, 0.28, 0.053], [-0.36, -0.58, 0.053], [0.69, 0.15, 0.079], [0.63, -0.31, 0.078], [0.53, 0.71, 0.049], [-0.17, 0.65, 0.073]],
    [[-0.39, -0.54, 0.058], [0.62, -0.69, 0.07], [0.79, 0.58, 0.041], [0.59, 0.21, 0.055], [-0.44, 0.48, 0.059], [-0.71, 0.13, 0.046]],
    [[-0.16, 0.69, 0.043], [-0.64, 0.71, 0.050], [0.59, -0.07, 0.049], [-0.28, -0.43, 0.050], [0.18, -0.75, 0.045], [-0.78, -0.11, 0.040]],
    [[-0.62, -0.75, 0.054], [0.30, 0.70, 0.048], [-0.46, 0.61, 0.041], [0.04, -0.68, 0.054], [0.60, -0.04, 0.060], [0.74, -0.79, 0.061]],
    [[0.70, -0.20, 0.068], [0.25, -0.61, 0.056], [-0.46, -0.25, 0.054], [-0.32, 0.49, 0.060], [-0.24, -0.68, 0.051], [0.65, 0.27, 0.044]],
    [[0.05, -0.60, 0.044], [-0.62, -0.38, 0.057], [0.80, 0.36, 0.072], [-0.75, 0.11, 0.065], [-0.17, 0.47, 0.073], [0.39, 0.74, 0.074]],
    [[-0.18, -0.64, 0.066], [0.77, 0.73, 0.068], [-0.03, 0.72, 0.067], [0.39, -0.61, 0.078], [-0.70, 0.21, 0.063], [0.67, 0.09, 0.064]]
])


class Scenario(BaseScenario):
    def __init__(self, arglist=None):
        self.arglist = arglist
        self.algorithm = arglist.algorithm
        self.constraint_task = getattr(arglist, "constraint_task", None)
        self.constraint_max_obstacles = int(
            getattr(arglist, "constraint_max_obstacles", 3))
        self.is_constraint_bank = str(self.algorithm).endswith("_aaai_bank")
        if self.is_constraint_bank:
            if self.constraint_task not in ("angle", "range", "speed", "cbf"):
                raise ValueError(
                    "{}_aaai_bank requires --constraint_task to be one of "
                    "angle, range, speed, cbf".format(str(self.algorithm).split("_")[0]))
            # v1 persists a fixed 3 x [relative_x, relative_y, radius] CBF
            # schema.  Accept fewer runtime obstacles by zero-padding, but do
            # not silently discard a fourth obstacle.
            if self.constraint_task == "cbf":
                if self.constraint_max_obstacles != 3:
                    raise ValueError(
                        "constraint-bank v1 requires --constraint_max_obstacles 3; got {}"
                        .format(self.constraint_max_obstacles))
                if int(arglist.obstacle_num) > self.constraint_max_obstacles:
                    raise ValueError(
                        "constraint-bank CBF supports at most {} obstacles; got {}"
                        .format(self.constraint_max_obstacles, arglist.obstacle_num))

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
        self.rew_out_speed = self.arglist.rew_out_speed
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
        # obstacle_pos = self.generate_obstacle()
        index = np.random.randint(0, len(pos_obs) - 1)
        obstacle_pos = pos_obs[index]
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
        attempts = 0
        max_attempts = max(10000, self.num_pois * 1000)
        while generated < self.num_pois:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    "Unable to place {} POIs outside {} obstacles after {} attempts"
                    .format(self.num_pois, len(world.obstacles), max_attempts)
                )
            random_pos = np.random.uniform(-0.8 * self.env_range, 0.8 * self.env_range, (1, 2))

            inside_obstacle = any(
                np.linalg.norm(obstacle.state.p_pos - random_pos[0])
                < obstacle.size + self.env_range * 0.01
                for obstacle in world.obstacles
            )
            if inside_obstacle:
                continue

            world.landmarks[generated].state.p_pos = random_pos[0]
            world.landmarks[generated].state.p_angle = np.random.uniform(-180, 180)
            generated += 1

    def reward(self, agent, world):
        rew = 0.0
        for poi in world.landmarks:
            if poi.just:
                poi.just = False
                cov = world.coverage_rate
                rew += (self.rew_cover * math.exp(cov)) * poi.consume
                poi.consume = 0.0

        # 全部覆盖完成
        if all([poi.done for poi in world.landmarks]):
            rew += self.arglist.rew_done

        # 出界惩罚
        for ag in world.agents:
            abs_pos = np.abs(ag.state.p_pos)
            rew += np.sum(abs_pos[abs_pos > 1] - 1) * self.rew_out  # 对出界部分的长度进行计算
            if (abs_pos > 1.2 * self.env_range).any():
                rew += self.rew_out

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
            
        # 联合线速度/角速度软约束惩罚
        if is_constraint_algorithm(self.algorithm, "speed", self.arglist):
            for ag in world.agents:
                linear_limit = speed_limit(ag, world.arglist)
                linear_speed = ag.state.p_vel[0]
                linear_violation = max(
                    0.0,
                    (linear_speed - linear_limit) / max(ag.max_speed - linear_limit, 1e-6),
                )
                angular_limit = angular_speed_limit(ag, world.arglist)
                angular_speed = abs(ag.state.p_vel[1])
                angular_violation = max(
                    0.0,
                    (angular_speed - angular_limit)
                    / max(ag.max_angle_speed - angular_limit, 1e-6),
                )
                rew += self.rew_out_speed * (linear_violation + angular_violation)
        return rew

    def observation(self, agent, world):
        # 邻居的观测
        info_agents = []
        for other in world.agents:
            if other is agent:
                continue
            info_agents.append(other.state.p_pos - agent.state.p_pos)
            info_agents.append([normalize_angle(other.state.p_angle - agent.state.p_angle)])

        
            
            # obs_num = 1
            # if len(world.obstacles) > 0 and len(world.obstacles) >= obs_num:
            #     obstacles = sort_obstacles(world, agent)
            #     for i, obst in enumerate(obstacles):
            #         if i >= obs_num:
            #             break
            #         info_obstacle.append(obst.state.p_pos - agent.state.p_pos)
            #         info_obstacle.append([obst.size])
            # else:
            #     info_obstacle.append([0, 0, 0])

        # 目标点的观测
        info_pois = []
        if self.observation_type == 1:
            info_pois = agent.poi_info.tolist()
        elif self.observation_type == 2:
            for poi in world.landmarks:
                info_pois.append(poi.state.p_pos - agent.state.p_pos)
                info_pois.append([max(poi.m_energy - poi.energy, 0)])
        
        # 障碍物的观测
        info_new = []
        if is_constraint_algorithm(self.algorithm, "cbf", self.arglist):
            for obst in world.obstacles:
                info_new.append(obst.state.p_pos - agent.state.p_pos)
                info_new.append([obst.size])
            if self.is_constraint_bank:
                for _ in range(len(world.obstacles), self.constraint_max_obstacles):
                    info_new.append([0.0, 0.0])
                    info_new.append([0.0])
            return [np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + [[agent.state.p_angle]] +
                               info_agents + info_pois), np.concatenate(info_new) if info_new else np.array(info_new)]
            
        elif is_constraint_algorithm(self.algorithm, "speed", self.arglist):
            linear_limit = speed_limit(agent, world.arglist)
            linear_speed = agent.state.p_vel[0]
            angular_limit = angular_speed_limit(agent, world.arglist)
            angular_speed = abs(agent.state.p_vel[1])
            info_new = [
                linear_speed / linear_limit,
                (linear_limit - linear_speed) / linear_limit,
                angular_speed / angular_limit,
                (angular_limit - angular_speed) / angular_limit,
            ]
            return [np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + [[agent.state.p_angle]] +
                              info_agents + info_pois), np.array(info_new)]
        elif (is_constraint_algorithm(self.algorithm, "angle", self.arglist)
              or is_constraint_algorithm(self.algorithm, "range", self.arglist)):
            info_new = [agent.r_cover, agent.angle_cover]
            return [np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + [[agent.state.p_angle]] +
                               info_agents + info_pois), np.array(info_new)]
        else:
            return [np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + [[agent.state.p_angle]] +
                              info_agents + info_pois), np.array(info_new)]

    def done(self, agent, world):
        for ag in world.agents:
            abs_pos = np.abs(ag.state.p_pos)
            if (abs_pos > 1.5 * self.env_range).any():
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
