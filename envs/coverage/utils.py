import math
import numpy as np
import operator


def normalize_angle(angle):
    """Normalize an angle in degree to :math:`[0, 360)`."""
    return (angle + 180) % 360.0 - 180.0


# environment
def angle_diff(angle1, angle2):
    """Calculate the difference between two angles."""
    return abs(normalize_angle(angle1 - angle2))


# coverage_0
def angle_sub(angle1, angle2):
    return ((angle1 - angle2) + 180.0) % 360.0 - 180.0


def find_circle_intersections(x1, y1, r1, x2, y2, r2):
    """
    求两个圆的交点坐标，圆1：圆心(x1,y1),半径r1；圆1：圆心(x2,y2),半径r2
    """
    p1 = np.array([x1, y1], dtype=np.float64)
    p2 = np.array([x2, y2], dtype=np.float64)
    d = np.linalg.norm(p2 - p1)
    if d <= 1e-12 or d > r1 + r2 or d < abs(r1 - r2):
        return []

    a = (r1 ** 2 - r2 ** 2 + d ** 2) / (2 * d)
    h_sq = r1 ** 2 - a ** 2
    if h_sq < -1e-12:
        return []

    h = math.sqrt(max(h_sq, 0.0))
    direction = (p2 - p1) / d
    base = p1 + a * direction
    offset = h * np.array([-direction[1], direction[0]])
    if h <= 1e-12:
        return [base]
    return [base + offset, base - offset]


def eva_cost(R_pos, head_angle, T_pos):
    head_angle = np.radians(head_angle)
    # 计算RR_向量与向量RT之间的夹角
    RR_ = np.array([math.cos(head_angle), math.sin(head_angle)])
    RT = T_pos - R_pos
    d_RT = np.linalg.norm(RT)
    cos_ = np.dot(RR_, RT) / d_RT
    theta = np.arccos(cos_)
    s = (18 * theta / math.pi - 6)
    angle_cost = s / (1 + abs(s)) + 1
    return angle_cost / 4 + d_RT


def cross_product(vector1, vector2):
    """
    求两个向量的叉乘
    """
    return vector1[0] * vector2[1] - vector1[1] * vector2[0]


def time_cost(agent, poi, obstacle):
    """
    根据论文中的时间优先相关公式计算智能体到目标点的最短距离
    如果有障碍物存在，计算智能体和目标点的连线上是否有障碍物，若有则排序时排后面，这里处理的方法是加上一个较大值1
    """

    theta = np.radians(agent.state.p_angle)
    RR_ = np.array([math.cos(theta), math.sin(theta)])
    RT = poi.state.p_pos - agent.state.p_pos
    v_min, w_max = agent.min_speed, agent.max_angle_speed
    r = v_min / w_max
    rt_norm = np.linalg.norm(RT)
    if rt_norm <= 1e-12:
        return 0.0
    delta_cos = (RR_[0] * RT[0] - RR_[1] * RT[1]) / (np.linalg.norm(RR_) * rt_norm)
    delta = np.arccos(np.clip(delta_cos, -1.0, 1.0))
    center1 = np.array([r * math.sin(theta), -r * math.cos(theta)]) + agent.state.p_pos
    center2 = np.array([-r * math.sin(theta), r * math.cos(theta)]) + agent.state.p_pos

    def time2target(O1, O2):
        dis2o1 = np.linalg.norm(O1 - poi.state.p_pos)
        OR = agent.state.p_pos - O1
        alpha = 0
        if dis2o1 > r:  # 最短路径为RS
            dis_BT = math.sqrt(dis2o1 ** 2 - r ** 2)
            gamma = math.atan(dis_BT / r)
            OT = poi.state.p_pos - O1
            if dis_BT > 0:
                cosine_value = (OR[0] * OT[0] - OR[1] * OT[1]) / (np.linalg.norm(OT) * np.linalg.norm(OR))
                alpha = math.acos(np.clip(cosine_value, -1, 1))
                if delta < 0.5 * math.pi:
                    alpha = 2 * math.pi - alpha
            beta = 2 * math.pi - alpha - gamma
            return beta / w_max + dis_BT / v_min
        else:
            sols = find_circle_intersections(O2[0], O2[1], 2 * r, poi.state.p_pos[0], poi.state.p_pos[1], r)
            O3 = None
            for sol in sols:
                O_lr = sol - O1
                if cross_product(OR, O_lr) > 0:
                    O3 = sol
            if O3 is None:
                return dis2o1 / max(v_min, 1e-12)
            pos_B = np.array((O3 + O1) / 2, dtype=np.float64)
            alpha = 2 * math.asin(np.linalg.norm(pos_B - agent.state.p_pos) / (2 * r))
            beta = 2 * math.pi - 2 * np.arcsin((np.linalg.norm(pos_B - poi.state.p_pos)) / (2 * r))
            return (alpha + beta) / w_max

    cost3 = 0
    for obst in obstacle:
        dis_line, _ = point_to_line_distance(agent.state.p_pos, poi.state.p_pos, obst.state.p_pos)
        if np.linalg.norm(agent.state.p_pos - obst.state.p_pos) <= np.linalg.norm(RT) and dis_line <= obst.size:
            cost3 = 1

    if cross_product(RR_, RT):
        return time2target(center1, center2) + cost3
    else:
        return time2target(center2, center1) + cost3


def safe_cost(agent, poi, obstacle):
    try:
        return time_cost(agent, poi, obstacle)
    except Exception as e:
        print(f"An error occurred in time_cost: {e}")
        return 5


def target_partition(world):
    """根据广义维诺划分进行全局目标分配，然后根据状态压缩编码更新智能体的观测"""
    def cell_index(agent, target):
        """根据智能体和目标点的位置确定维诺子单元"""
        RR_ = np.array([math.cos(np.radians(agent.state.p_angle)),
                        math.sin(np.radians(agent.state.p_angle))])
        RT = target.state.p_pos - agent.state.p_pos
        RT_norm = np.linalg.norm(RT)
        cos_theta = np.dot(RR_, RT) / RT_norm
        theta = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
        if cross_product(RR_, RT) < 0:  # 由于theta的范围只在[0,180],不能直接进行分区
            theta = 360 - theta
        idx = int(((theta + 30) % 360) // 60)   # 计算theta 判断分区
        return idx

    voronoi_cell = {key: [] for key in range(len(world.policy_agents))}
    for poi in world.landmarks:
        if not poi.done:
            costs = [safe_cost(ag, poi, world.obstacles) for ag in world.agents]
            min_index, min_cost = min(enumerate(costs), key=operator.itemgetter(1))
            voronoi_cell[min_index].append(poi)
    for i, ag in enumerate(world.agents):
        div_cell = {key: [] for key in range(6)}      # 进行6分区
        if len(voronoi_cell[i]):
            for poi in voronoi_cell[i]:
                index = cell_index(ag, poi)
                div_cell[index].append(poi)
            # 计算每个分区的最小值
            for idx in range(6):
                poi_list = div_cell[idx]
                if not poi_list:
                    ag.poi_info[idx] = np.array([0, 0, 0, 0])
                else:
                    min_poi = min(poi_list, key=lambda p: safe_cost(ag, p, world.obstacles))
                    ag.poi_info[idx] = np.array([
                        len(poi_list),
                        max(min_poi.m_energy - min_poi.energy, 0),
                        min_poi.state.p_pos[0] - ag.state.p_pos[0],
                        min_poi.state.p_pos[1] - ag.state.p_pos[1]])
        else:
            # 如果当前智能体的维诺单元中没有目标点，则将全局中的最近点添加到观测中
            ag.poi_info = np.zeros((6, 4))
            poi_list = []
            for poi in world.landmarks:
                if not poi.done:
                    poi_list.append(poi)
            if len(poi_list) > 0:
                min_poi = min(poi_list, key=lambda p: safe_cost(ag, p, world.obstacles))
                index = cell_index(ag, min_poi)
                ag.poi_info[index] = np.array([1, max(min_poi.m_energy - min_poi.energy, 0),
                                               min_poi.state.p_pos[0] - ag.state.p_pos[0],
                                               min_poi.state.p_pos[1] - ag.state.p_pos[1]])


def sort_obstacles(world, agent):
    """
    将环境中的障碍物按到智能体的距离排序
    """

    # 1. 计算每个 obstacle 到 agent 的距离
    distances = []
    for obst in world.obstacles:
        distance = np.linalg.norm(obst.state.p_pos - agent.state.p_pos)  # 使用 NumPy 计算欧氏距离
        distances.append(distance)

    # 2. 创建一个 (distance, obstacle) 对的列表
    obstacle_distance_pairs = list(zip(distances, world.obstacles))

    # 3. 根据距离对列表进行排序
    obstacle_distance_pairs.sort(key=lambda x: x[0])  # 使用 lambda 函数提取距离作为排序的 key

    # 4. 提取排序后的 obstacles 列表
    sorted_obstacles = [obstacle for distance, obstacle in obstacle_distance_pairs]

    return sorted_obstacles


def polar2cartesian(rho, phi):
    r"""Convert polar coordinates to cartesian coordinates **in degrees**, element-wise.

    .. math::
        \operatorname{polar2cartesian} ( \rho, \phi ) = \left( \rho \cos_{\text{deg}} ( \phi ), \rho \sin_{\text{deg}} ( \phi ) \right)
    """  # pylint: disable=line-too-long

    phi_rad = np.deg2rad(phi)
    return rho * np.array([np.cos(phi_rad), np.sin(phi_rad)])


def arctan2_deg(y, x):
    r"""Element-wise arc tangent of y/x **in degrees**.

    .. math::
        \operatorname{arctan2}_{\text{deg}} ( y, x ) = \frac{180}{\pi} \arctan \left( \frac{y}{x} \right)
    """

    return np.rad2deg(np.arctan2(y, x))


def arcsin_deg(x):
    r"""Trigonometric inverse sine **in degrees**, element-wise.

    .. math::
        \arcsin_{\text{deg}} ( x ) = \frac{180}{\pi} \arcsin ( x )
    """

    return np.rad2deg(np.arcsin(x))


# CoverageWorld
def point_to_line_distance(A, B, C):
    x1, y1 = A
    x2, y2 = B
    x3, y3 = C

    # 计算AB向量
    AB = B - A
    # 计算AC向量
    AC = C - A

    # 计算AC在AB上的投影点D
    projection_length = np.dot(AC, AB) / np.dot(AB, AB)
    D = A + projection_length * AB

    # 计算C到D的距离
    distance = np.linalg.norm(C - D)

    # 判断投影点是否在AB线段上
    in_plag = min(x1, x2) <= x3 <= max(x1, x2) and min(y1, y2) <= y3 <= max(y1, y2)

    return distance, in_plag


class Vector2D:  # pylint: disable=missing-function-docstring
    """2D Vector."""

    def __init__(self, vector=None, norm=None, angle=None, origin=None):
        self.origin = origin
        self._vector = None
        self._angle = None
        self._norm = None
        if vector is not None and norm is None and angle is None:
            self.vector = np.asarray(vector, dtype=np.float64)
        elif vector is None and norm is not None and angle is not None:
            self.angle = angle
            self.norm = norm
        else:
            raise ValueError

    @property
    def vector(self):
        if self._vector is None:
            self._vector = polar2cartesian(self._norm, self._angle)
        return self._vector

    @vector.setter
    def vector(self, value):
        self._vector = np.asarray(value, dtype=np.float64)
        self._norm = None
        self._angle = None

    @property
    def x(self):
        return self.vector[0]

    @property
    def y(self):
        return self.vector[-1]

    @property
    def endpoint(self):
        return self.origin + self.vector

    @endpoint.setter
    def endpoint(self, value):
        endpoint = np.asarray(value, dtype=np.float64)
        self.vector = endpoint - self.origin

    @property
    def angle(self):
        if self._angle is None:
            self._angle = arctan2_deg(self._vector[-1], self._vector[0])
        return self._angle

    @angle.setter
    def angle(self, value):
        self._angle = normalize_angle(float(value))
        self._vector = None

    @property
    def norm(self):
        if self._norm is None:
            self._norm = np.linalg.norm(self._vector)
        return self._norm

    @norm.setter
    def norm(self, value):
        angle = self.angle
        self._norm = abs(float(value))
        self._vector = None
        if value < 0.0:
            self.angle = angle + 180.0

    def copy(self):
        return Vector2D(vector=self.vector.copy(), origin=self.origin)

    def __eq__(self, other):
        assert isinstance(other, Vector2D)

        return self.angle == other.angle

    def __ne__(self, other):
        return not self == other

    def __imul__(self, other):
        self.norm = self.norm * other

    def __add__(self, other):
        assert isinstance(other, Vector2D)

        return Vector2D(vector=self.vector + other.vector, origin=self.origin)

    def __sub__(self, other):
        assert isinstance(other, Vector2D)

        return Vector2D(vector=self.vector - other.vector, origin=self.origin)

    def __mul__(self, other):
        return Vector2D(norm=self.norm * other, angle=self.angle, origin=self.origin)

    def __rmul__(self, other):
        return self * other

    def __div__(self, other):
        return Vector2D(norm=self.norm / other, angle=self.angle, origin=self.origin)

    def __pos__(self):
        return self

    def __neg__(self):
        return Vector2D(vector=-self.vector, origin=self.origin)

    def __array__(self):
        return self.vector.copy()
