import math
import operator
import numpy as np
from envs.coverage.utils import point_to_line_distance as ptld, safe_cost
from envs.coverage.utils import angle_diff, Vector2D, arcsin_deg, normalize_angle
from envs.coverage.core import World


# Kept as the backward-compatible default for callers that do not carry an
# argparse namespace (for example, lightweight metric tests).
SPEED_CONSTRAINT_RATIO = 0.3


def is_constraint_algorithm(algorithm, constraint, arglist=None):
    """Return whether the active environment constraint matches ``constraint``.

    Legacy experiments encode the task in the algorithm suffix.  Constraint-bank
    experiments deliberately use one common algorithm name, so their explicit
    ``constraint_task`` is the source of truth instead.  The optional namespace
    keeps the old two-argument helper API intact for older callers and tests.
    """
    algorithm = str(algorithm)
    if algorithm.endswith("_aaai_bank"):
        return str(getattr(arglist, "constraint_task", "")).lower() == str(constraint)
    return algorithm.endswith("_{}".format(constraint)) or algorithm.endswith("_{}_head".format(constraint))


def speed_constraint_ratio(arglist=None):
    """Return one validated speed-limit ratio for reward, observation and metrics."""
    ratio = float(getattr(arglist, "speed_limit_ratio", SPEED_CONSTRAINT_RATIO))
    if not 0.0 < ratio <= 1.0:
        raise ValueError("speed_limit_ratio must be in (0, 1], got {}".format(ratio))
    return ratio


def speed_limit(agent, arglist=None):
    return speed_constraint_ratio(arglist) * agent.max_speed


def angular_speed_constraint_ratio(arglist=None):
    """Return the validated angular-rate limit ratio for speed constraints."""
    ratio = float(getattr(arglist, "angular_speed_limit_ratio", SPEED_CONSTRAINT_RATIO))
    if not 0.0 < ratio <= 1.0:
        raise ValueError("angular_speed_limit_ratio must be in (0, 1], got {}".format(ratio))
    return ratio


def angular_speed_limit(agent, arglist=None):
    return angular_speed_constraint_ratio(arglist) * agent.max_angle_speed


class CoverageWorld(World):
    def __init__(self):
        super(CoverageWorld, self).__init__()
        self.collision = False
        self.outRange = False
        self.env_range = None  # 环境的范围
        self.buffer_size = None  # 智能体和障碍物的最小缓冲距离
        self.coverage_rate = 0.0  # 每次step后重新计算
        self.connect = False  # 当前是否强连通
        self.dist_mat = np.zeros([4, 4])  # agents之间的距离矩阵, 对角线为1e5
        self.adj_mat = np.zeros([4, 4])  # 标准r_comm下的邻接矩阵, 对角线为0
        self.dt = 0.1

    def step(self):
        p_force = [None for _ in range(len(self.agents))]
        p_force = self.apply_action_force(p_force)  # 得到位置控制率
        self.integrate_state(p_force)
        self.update_collision()  # evaluate the state produced by the current action
        self.update_energy()

    def update_collision(self):
        self.collision = False
        self.outRange = False
        self.out_speed = False
        # 检查出界
        for ag in self.agents:
            abs_pos = np.abs(ag.state.p_pos)
            if (abs_pos > 1.2 * self.env_range).any():  # 任意一维大于1.2则认为出界
                self.outRange = True
                # print("out")
                break

        # 检查与障碍物碰撞
        for ag in self.agents:
            if self.collision:
                break
            if not ag.alive:
                continue
            for obst in self.obstacles:
                dist = np.linalg.norm(ag.state.p_pos - obst.state.p_pos)
                if dist < (ag.size + obst.size):
                    self.collision = True
                    # ag.alive = False
                    # ag.color = [1.0, 0.0, 0.0]
                    # print("obst col")
                    break

        # 检查无人机碰撞
        for i, ag in enumerate(self.agents):
            if self.collision:
                break
            if not ag.alive:
                continue
            for ag2 in self.agents[i + 1:]:
                if not ag2.alive:
                    continue
                dist = np.linalg.norm(ag.state.p_pos - ag2.state.p_pos)
                if dist < 2 * ag.size:
                    self.collision = True
                    # ag.alive = False
                    # ag.color = [1.0, 0.0, 0.0]
                    # ag2.alive = False
                    # ag2.color = [1.0, 0.0, 0.0]
                    # print("agent col")
                    break
        
        # 检查联合线速度/角速度约束
        if is_constraint_algorithm(self.arglist.algorithm, "speed", self.arglist):
            for i, ag in enumerate(self.agents):
                if self.collision or self.out_speed:
                    break
                if not ag.alive:
                    continue
                linear_limit = speed_limit(ag, self.arglist)
                angular_limit = angular_speed_limit(ag, self.arglist)
                if (ag.state.p_vel[0] > linear_limit
                        or abs(ag.state.p_vel[1]) > angular_limit):
                    self.out_speed = True

    def apply_action_force(self, p_force):
        for i, agent in enumerate(self.agents):
            p_force[i] = agent.action.u
        return p_force

    def integrate_state(self, p_force):
        for i, entity in enumerate(self.agents):
            if not entity.movable or not entity.alive:
                continue
            if p_force[i] is not None:
                entity.state.p_vel = p_force[i]
            # 对线速度进行限幅
            if entity.max_speed is not None and entity.state.p_vel[0] > entity.max_speed:
                entity.state.p_vel[0] = entity.max_speed
            if entity.min_speed is not None and entity.state.p_vel[0] < entity.min_speed:
                entity.state.p_vel[0] = entity.min_speed
            # 对角速度进行限幅
            if entity.max_angle_speed is not None and np.abs(entity.state.p_vel[1]) > entity.max_angle_speed:
                entity.state.p_vel[1] = entity.state.p_vel[1] / np.abs(entity.state.p_vel[1]) * entity.max_angle_speed
            # 位姿更新
            entity.state.p_angle += math.degrees(entity.state.p_vel[1]) * self.dt
            entity.state.p_angle = normalize_angle(entity.state.p_angle)  # 角度变换，角度变成弧度，将角度限制在0-2*pi
            entity.state.p_pos[0] += entity.state.p_vel[0] * math.cos(math.radians(entity.state.p_angle)) * self.dt
            entity.state.p_pos[1] += entity.state.p_vel[0] * math.sin(math.radians(entity.state.p_angle)) * self.dt

    def update_energy(self):
        num_done = 0
        for poi in self.landmarks:
            if poi.done:
                num_done += 1
            else:
                for agent in self.agents:
                    if not agent.alive:
                        continue
                    dist = np.linalg.norm(poi.state.p_pos - agent.state.p_pos)
                    # beta为目标位置相对于智能体的方位角，delta为目标方位角和朝向角度之差
                    beta = np.arctan2(poi.state.p_pos[1] - agent.state.p_pos[1],
                                      poi.state.p_pos[0] - agent.state.p_pos[0])
                    beta = normalize_angle(np.degrees(beta))
                    delta = angle_diff(beta, agent.state.p_angle)
                    # 如果在覆盖范围之内，即小于覆盖半径且朝向角和目标方位角之差小于覆盖角度
                    if dist <= agent.r_cover and delta < agent.angle_cover / 2:
                        # 基于扇形感知的能量函数
                        c1 = max(0, agent.r_cover - dist)
                        c2 = max(0, (agent.angle_cover / 2 - delta) * math.pi / 180.0)
                        c3 = max(0, (agent.angle_cover / 2 + delta) * math.pi / 180.0)
                        consume = 20 * (c1 * c2 * c3) / (c1 * c2 + c1 * c3 + c2 * c3)
                        # 判断是否被障碍物遮挡，考虑能量削减。还得考虑智能体不能在障碍物里面
                        for obstacle in self.obstacles:
                            # 如果障碍物透明
                            if obstacle.transmittance >= 1:
                                pass
                            # 如果障碍物不透明，修正累积的能量
                            else:
                                # 计算距离并判断障碍物是否在两者中间
                                obs_d, between_flag = ptld(agent.state.p_pos, poi.state.p_pos, obstacle.state.p_pos)
                                # 判断智能体是否在障碍物外面
                                out_flag = np.linalg.norm(agent.state.p_pos - obstacle.state.p_pos) > (
                                        agent.size + obstacle.size)
                                if obs_d < obstacle.size and between_flag and out_flag:  # 目标点被障碍物挡住
                                    # 计算遮挡长度
                                    occlusion_length = np.sqrt(np.square(obstacle.size) - np.square(obs_d))
                                    # 遮挡长度和障碍物半径之比，来计算遮挡比例
                                    un_occlusion_rate = 1 - occlusion_length / obstacle.size
                                    # 通过透过率和遮挡比来计算能量
                                    consume = consume * un_occlusion_rate * obstacle.transmittance
                                elif not out_flag:  # 智能体在障碍物里面（出错）,不累计能量无奖励
                                    consume = 0
                                else:  # 障碍物不在两者间，则不考虑遮挡
                                    pass
                        poi.consume += consume
                if poi.consume > 0.0:
                    # 限制覆盖能量大小，最大为m_energy
                    poi.energy += poi.consume
                    if poi.energy > poi.m_energy:
                        poi.consume -= poi.energy - poi.m_energy
                        poi.energy = poi.m_energy
                    poi.just = True

                if poi.energy >= poi.m_energy:
                    poi.done = True
                    poi.just = True
                    num_done += 1
                    poi.color = np.array([0.25, 1.0, 0.25])
                poi.color = np.array([0.25, 0.25 + poi.energy / poi.m_energy * 0.75, 0.25])
        self.coverage_rate = num_done / len(self.landmarks)

    def poi_partition_show(self):
        colors = np.array([
            [1.0, 0.0, 0.0],  # 红色
            [0.0, 0.0, 1.0],  # 蓝色
            [1.0, 0.5, 0.0],  # 黄色
            [0.5, 0.0, 0.5]  # 紫色
        ])
        for poi in self.landmarks:
            if not poi.done:
                # costs = [eva_cost(ag.state.p_pos, ag.state.p_angle, poi.state.p_pos) for ag in self.agents]
                costs = [safe_cost(ag, poi, self.obstacles) for ag in self.agents]
                min_index, min_cost = min(enumerate(costs), key=operator.itemgetter(1))
                poi.color = colors[min_index]
