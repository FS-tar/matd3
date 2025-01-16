import math
import operator

import gym
from gym import spaces
import numpy as np
from scipy.optimize import minimize
from envs.coverage.utils import eva_cost, safe_cost, angle_diff


class MultiAgentEnv(gym.Env):
    metadata = {
        'render.modes': ['human', 'rgb_array']
    }

    def __init__(self, world, reset_callback=None, reward_callback=None,
                 observation_callback=None, info_callback=None,
                 done_callback=None, shared_viewer=True):

        self.viewer = None
        self.render_geoms_xform = None
        self.render_geoms = None
        self.world = world
        self.agents = self.world.policy_agents
        self.landmarks = world.landmarks
        self.obstacle = world.obstacles
        # set required vectorized gym env property
        self.n = len(world.policy_agents)
        # scenario callbacks
        self.reset_callback = reset_callback
        self.reward_callback = reward_callback
        self.observation_callback = observation_callback
        self.info_callback = info_callback
        self.done_callback = done_callback
        # environment parameters
        self.discrete_action_space = True
        # if true, action is a number 0...N, otherwise action is a one-hot N-dimensional vector
        self.discrete_action_input = False
        # if true, even the action is continuous, action will be performed discretely
        self.force_discrete_action = world.discrete_action if hasattr(world, 'discrete_action') else False
        # if true, every agent has the same reward
        self.shared_reward = world.collaborative if hasattr(world, 'collaborative') else False
        self.time = 0
        self.stepnum = 0

        self.safe_control = world.arglist.safe_control
        self.border_CBF = world.arglist.border_CBF

        # configure spaces
        self.action_space = []
        self.observation_space = []
        for agent in self.agents:
            total_action_space = []
            # physical action space

            u_action_space = spaces.Discrete(world.dim_p)
            if agent.movable:
                total_action_space.append(u_action_space)
            # communication action space
            # total action space
            self.action_space.append(total_action_space[0])
            # observation space
            obs_dim = len(observation_callback(agent, self.world))  # 根据coverage_0中的成员函数observation计算观测向量
            self.observation_space.append(spaces.Box(low=-np.inf, high=+np.inf, shape=(obs_dim,), dtype=np.float32))
            # gym.space.Box是OpenAI gym中的一个空间类，用来表示具有连续值的状态或动作空间，shape表示空间的形状

        # rendering
        self.shared_viewer = shared_viewer
        self.viewers = [None]
        self._reset_render()

    def get_poi_info(self):
        voronoi_cell = {key: [] for key in range(self.n)}
        for poi in self.landmarks:
            if not poi.done:
                # costs = [eva_cost(ag.state.p_pos, ag.state.p_angle, poi.state.p_pos) for ag in self.agents]
                costs = [safe_cost(ag, poi, self.obstacle) for ag in self.agents]
                min_index, min_cost = min(enumerate(costs), key=operator.itemgetter(1))
                voronoi_cell[min_index].append(poi)
        for i, ag in enumerate(self.agents):
            if len(voronoi_cell[i]):
                # 进行6分区
                div_cell = {key: [] for key in range(6)}
                RR_ = np.array([math.cos(np.radians(ag.state.p_angle)),
                                math.sin(np.radians(ag.state.p_angle))])
                for poi in voronoi_cell[i]:
                    # 计算RR_与RT的夹角theta，并根据叉乘的大小判断正负，顺时针为负
                    RT = poi.state.p_pos - ag.state.p_pos
                    RT_norm = np.linalg.norm(RT)
                    cos_theta = np.dot(RR_, RT) / RT_norm
                    theta = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
                    if np.cross(RR_, RT) < 0:  # 顺时针为负
                        theta = 360 - theta
                    # 计算theta 判断分区
                    index = int(((theta + 30) % 360) // 60)
                    div_cell[index].append(poi)
                # 计算每个分区的最小值
                for idx in range(6):
                    poi_list = div_cell[idx]
                    if not poi_list:
                        ag.poi_info[idx] = np.array([0, 0, 0, 0])
                    else:
                        # min_poi = min(poi_list, key=lambda p: eva_cost(ag.state.p_pos, ag.state.p_angle, p.state.p_pos))
                        min_poi = min(poi_list, key=lambda p: safe_cost(ag, p, self.obstacle))
                        ag.poi_info[idx] = np.array([
                            len(poi_list),
                            max(min_poi.m_energy - min_poi.energy, 0),
                            min_poi.state.p_pos[0] - ag.state.p_pos[0],
                            min_poi.state.p_pos[1] - ag.state.p_pos[1]
                        ])
            else:
                ag.poi_rew = np.zeros((6, 4))
                idx = 0
                for j, ag2 in enumerate(self.agents):
                    if i != j and len(voronoi_cell[i]) != 0:
                        max_poi = max(voronoi_cell[j],
                                      key=lambda p: eva_cost(ag2.state.p_pos, ag2.state.p_angle, p.state.p_pos))
                        ag2.poi_info[idx] = np.array([
                            1, max(max_poi.m_energy - max_poi.energy, 0),
                            max_poi.state.p_pos[0] - ag.state.p_pos[0],
                            max_poi.state.p_pos[1] - ag.state.p_pos[1]
                        ])
                        idx += 1

    def step(self, action_n):  # action_n为4*3的列表
        obs_n = []
        self.agents = self.world.policy_agents

        for i, agent in enumerate(self.agents):
            if self.safe_control and agent.alive:
                try:
                    a_n = self.update_CBF3(agent, action_n[i])
                    action_n[i] = a_n
                except Exception as e:
                    print(f"An error occurred in CBF: {e}")
            self._set_action(action_n[i], agent)

        # advance world state
        self.world.step()

        # record observation for each agent
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))

        # 周期性更新观测
        if self.world.arglist.observation_type == 1 and self.stepnum % 15 == 0:
            try:
                self.get_poi_info()
            except Exception as e:
                print(f"An error occurred in poi partition: {e}")
        self.stepnum += 1

        # 协作任务共同奖励
        reward_n = [self._get_reward(self.agents[0]) * self.n] * self.n
        done_n = [self._get_done(self.agents[0])] * self.n

        return action_n, obs_n, reward_n, done_n, self.world.solve_flag

    def update_CBF(self, agent, action_n):
        buffer = 0.1 * self.world.env_range
        l = 0.5 * agent.size
        cons = ()
        theta = math.radians(agent.state.p_angle)
        pos_p = agent.state.p_pos + np.array([l * math.cos(theta), l * math.sin(theta)])

        trans = np.zeros((2, 2))
        trans[0, 0] = 2 * math.cos(theta)
        trans[0, 1] = -2 * l * math.sin(theta)
        trans[1, 0] = 2 * math.sin(theta)
        trans[1, 1] = 2 * l * math.cos(theta)

        # 控制率的边界限制
        v_min, v_max, w_max = agent.min_speed, agent.max_speed, agent.max_angle_speed

        def v_min_bound(x):  # 使用默认参数特性来捕获i的值
            return x[0] - v_min

        def v_max_bound(x):
            return -x[0] + v_max

        def w_bound(x):
            return -abs(x[1]) + w_max

        def k_bound(x):
            return x[2] - 1

        def collision_constraint(G_p, h_p):
            def v(u):
                return np.dot(G_p, u[0:2]) + h_p * u[2]

            return v

        def fun(udes):
            def v(u):
                delta_v = u[0] - udes[0]
                delta_w = u[1] - udes[2]
                delta_k = u[2] - udes[2]
                return np.sum(np.square(delta_v)) + 0.1 * np.sum(np.square(delta_w)) + 0.2 * np.sum(np.square(delta_k))

            return v

        cons = cons + ({'type': 'ineq', 'fun': v_min_bound},)
        cons = cons + ({'type': 'ineq', 'fun': v_max_bound},)
        cons = cons + ({'type': 'ineq', 'fun': w_bound},)
        cons = cons + ({'type': 'ineq', 'fun': k_bound},)

        # 智能体和障碍物的CBF
        for i, obst in enumerate(self.obstacle):
            pos_obs = obst.state.p_pos
            dis = np.linalg.norm(pos_p - pos_obs)
            safe_dis = obst.size + agent.size
            if dis > safe_dis + buffer:
                continue
            else:
                h_coll = dis ** 2 - safe_dis ** 2
                delta = np.zeros((1, 2))
                delta[0, 0] = (pos_p - pos_obs)[0]
                delta[0, 1] = (pos_p - pos_obs)[1]
                lgh = np.dot(delta, trans)
                h_p = h_coll ** 3
                cons = cons + ({'type': 'ineq', 'fun': collision_constraint(lgh, h_p)},)

        # 智能体之间
        for i, other in enumerate(self.agents):
            if other is agent:
                continue
            else:
                # beta = math.radians(self.agents[i].state.p_angle) + self.agents[j].state.p_vel[1] * self.world.dt
                # dx = self.agents[j].state.p_vel[0] * math.cos(beta) * self.world.dt
                # dy = self.agents[j].state.p_vel[0] * math.sin(beta) * self.world.dt
                # pos_j = self.agents[j].state.p_pos + np.array([dx, dy])
                dis = np.linalg.norm(pos_p - other.state.p_pos)
                safe_dis = 2 * agent.size + 2 * v_max * self.world.dt
                if dis > safe_dis + buffer:
                    continue
                else:
                    h_coll = dis ** 2 - safe_dis ** 2
                    delta = np.zeros((1, 2))
                    delta[0, 0] = (pos_p - other.state.p_pos)[0]
                    delta[0, 1] = (pos_p - other.state.p_pos)[1]
                    lgh = np.dot(delta, trans)
                    h_p = h_coll ** 3
                    cons = cons + ({'type': 'ineq', 'fun': collision_constraint(lgh, h_p)},)

        if self.border_CBF:
            # 出界约束
            x, y = pos_p
            if abs(x) > 0.9:
                h_coll = 1 - x ** 2
                trans_m = np.zeros((1, 2))
                trans_m[0, 0] = -2 * x * math.cos(theta)
                trans_m[0, 1] = 2 * l * math.sin(theta) * x
                h_p = h_coll ** 3
                cons = cons + ({'type': 'ineq', 'fun': collision_constraint(trans_m, h_p)},)

            if abs(y) > 0.9:
                h_coll = 1 - y ** 2
                trans_m = np.zeros((1, 2))
                trans_m[0, 0] = -2 * y * math.sin(theta)
                trans_m[0, 1] = -2 * l * math.cos(theta) * y
                h_p = h_coll ** 3
                cons = cons + ({'type': 'ineq', 'fun': collision_constraint(trans_m, h_p)},)

        udes = np.append(action_n, 1)
        udes[0] = abs(udes[0]) * v_max
        udes[1] *= w_max

        res = minimize(fun(udes), udes, constraints=cons, method='SLSQP')

        if not res.success:
            safe_action = udes
            print("failed", )
        else:
            safe_action = res.x

        a_n = safe_action[0:2]
        a_n[0] = safe_action[0] / v_max
        a_n[1] = safe_action[1] / w_max

        return a_n

    def update_CBF2(self, agent, action_n):
        x, y = agent.state.p_pos
        theta = math.radians(agent.state.p_angle)
        buffer = 0.2 * self.world.env_range
        rotation = 1  # 0为逆时针转，1为顺时针转, 2为直行

        # 控制率的边界限制
        v_min, v_max, w_max = agent.min_speed, agent.max_speed, agent.max_angle_speed
        r = v_min / w_max
        trans = np.zeros((2, 2))
        trans[0, 0] = 2 * math.cos(theta)
        trans[0, 1] = -2 * r * math.cos(theta)
        trans[1, 0] = 2 * math.sin(theta)
        trans[1, 1] = -2 * r * math.sin(theta)

        def v_min_bound(x):
            return x[0] - v_min

        def v_max_bound(x):
            return -x[0] + v_max

        def w_bound(x):
            return -abs(x[1]) + w_max

        def k_bound(x):
            return x[2] - 1

        def collision_constraint(G_p, hp):
            def v(u):
                return np.dot(G_p, u[0:2]) + hp * u[2]

            return v

        def fun(u_des):
            def v(u):
                delta_v = u[0] - u_des[0]
                delta_w = u[1] - u_des[2]
                delta_k = u[2] - u_des[2]
                return np.sum(np.square(delta_v)) + 0.1 * np.sum(np.square(delta_w)) + 0.2 * np.sum(np.square(delta_k))

            return v

        cons = ()
        cons = cons + ({'type': 'ineq', 'fun': v_min_bound},)
        cons = cons + ({'type': 'ineq', 'fun': v_max_bound},)
        cons = cons + ({'type': 'ineq', 'fun': w_bound},)
        cons = cons + ({'type': 'ineq', 'fun': k_bound},)

        for item in self.agents + self.obstacle:
            if item is agent:
                continue
            x_o, y_o = item.state.p_pos
            beta = math.atan2(y_o - y, x_o - x)
            alpha = angle_diff(beta, theta)
            dis = np.linalg.norm(item.state.p_pos - agent.state.p_pos)
            if (('agent' in item.name and alpha < 90 and dis < buffer) or
                    ('obstacle' in item.name) and dis < buffer):
                RR_ = np.array([math.cos(theta), math.sin(theta)])
                RT = np.array(item.state.p_pos - agent.state.p_pos)
                if RR_[0] * RT[1] - RR_[1] * RT[0] > 0:
                    center = np.array([x - r * math.sin(theta), y + r * math.cos(theta)])
                    rotation = 1  # 逆时针圆弧计算圆心，求解失败，顺时针转
                else:
                    center = np.array([x + r * math.sin(theta), y - r * math.cos(theta)])
                    rotation = 0
                d_safe = r + agent.size + item.size * 1.2
                h_coll = np.linalg.norm(center - item.state.p_pos) ** 2 - d_safe ** 2
                delta = np.zeros((1, 2))
                delta[0, 0] = center[0] - item.state.p_pos[0]
                delta[0, 1] = center[1] - item.state.p_pos[1]
                lgh = np.dot(delta, trans)
                h_p = h_coll
                cons = cons + ({'type': 'ineq', 'fun': collision_constraint(lgh, h_p)},)

        udes = np.append(action_n, 1)
        udes[0] = abs(udes[0]) * v_max
        udes[1] *= w_max

        res = minimize(fun(udes), udes, constraints=cons, method='SLSQP')
        rotation_map = [w_max, -w_max, 0]

        if not res.success:
            # print("failed", h_data)
            udes[0] = v_min
            udes[1] = rotation_map[rotation]
            safe_action = udes
        else:
            # print("success", h_data)
            safe_action = res.x

        a_n = safe_action[0:2]
        a_n[0] = safe_action[0] / v_max
        a_n[1] = safe_action[1] / w_max
        return a_n

    def update_CBF3(self, agent, action_n):
        # 控制率的边界限制
        v_min, v_max, w_max = agent.min_speed, agent.max_speed, agent.max_angle_speed

        def v_min_bound(x):
            return x[0] - v_min

        def v_max_bound(x):
            return -x[0] + v_max

        def w_bound(x):
            return -abs(x[1]) + w_max

        def k_bound(x):
            return x[2] - 1

        def collision_constraint(G_p, hp):
            def v(u):
                return np.dot(G_p, u[0:2]) + hp * u[2]

            return v

        def fun(u_des):
            def v(u):
                delta_u = u[0:2] - u_des[0:2]
                delta_k = u[2] - u_des[2]
                return np.sum(np.square(delta_u)) + 0.1 * np.sum(np.square(delta_k))

            return v

        cons = ()
        cons = cons + ({'type': 'ineq', 'fun': v_min_bound},)
        cons = cons + ({'type': 'ineq', 'fun': v_max_bound},)
        cons = cons + ({'type': 'ineq', 'fun': w_bound},)
        cons = cons + ({'type': 'ineq', 'fun': k_bound},)

        x, y = agent.state.p_pos
        theta = math.radians(agent.state.p_angle)
        sin, cos = math.sin(theta), math.cos(theta)
        r = v_min / w_max
        buffer = max(0.18 * self.world.env_range, r * 1.2)

        G = np.array([[cos, 0], [sin, 0], [0, 1]])  # g(x)
        O1 = np.array([r * sin + x, -r * cos + y])
        O2 = np.array([-r * sin + x, r * cos + y])
        rotation = 1
        h0 = buffer
        a = 100

        h_data = []
        h1_data = []
        h2_data = []

        for item in self.agents + self.obstacle:
            if item is agent:
                continue
            x_o, y_o = item.state.p_pos
            beta = math.atan2(y_o - y, x_o - x)
            alpha = angle_diff(beta, theta)
            dis = np.linalg.norm(item.state.p_pos - agent.state.p_pos)
            if (('agent' in item.name and alpha < 90 and dis < buffer) or
                    ('obstacle' in item.name) and dis < buffer):
                d_safe = r + agent.size + item.size * 1.5
                if 'agent' in item.name:
                    d_safe += 0.1
                h1 = np.linalg.norm(O1 - item.state.p_pos) ** 2 - d_safe ** 2
                h2 = np.linalg.norm(O2 - item.state.p_pos) ** 2 - d_safe ** 2
                l1 = math.exp(a * (h1 - h0))
                l2 = math.exp(a * (h2 - h0))
                h_coll = math.log(l1 + l2) / a + h0 - math.log(2) / a
                h_data.append(h_coll)
                h1_data.append(h1)
                h2_data.append(h2)
                # 偏导
                h1_x, h1_y = 2 * (x + r * sin - x_o), 2 * (y - r * cos - y_o)
                h1_t = h1_x * r * cos + h1_y * r * sin
                h2_x, h2_y = 2 * (x - r * sin - x_o), 2 * (y + r * cos - y_o)
                h2_t = -h2_x * r * cos - h2_y * r * sin
                h_x = (l1 * h1_x + l2 * h2_x) / (l1 + l2)
                h_y = (l1 * h1_y + l2 * h2_y) / (l1 + l2)
                h_t = (l1 * h1_t + l2 * h2_t) / (l1 + l2)
                lgh = np.dot(np.array([[h_x, h_y, h_t]]), G)
                h_p = h_coll
                cons = cons + ({'type': 'ineq', 'fun': collision_constraint(lgh, h_p)},)
                # 求解失败之后的转向
                RR_ = np.array([cos, sin])
                RT = np.array(item.state.p_pos - agent.state.p_pos)
                rotation = 1 if RR_[0] * RT[1] - RR_[1] * RT[0] > 0 else 0

        udes = np.append(action_n, 1)
        udes[0] = abs(udes[0]) * v_max
        udes[1] *= w_max

        res = minimize(fun(udes), udes, constraints=cons, method='SLSQP')
        rotation_map = [w_max, -w_max]

        if not res.success:
            # print("failed")
            udes[0] = v_min
            udes[1] = rotation_map[rotation]
            safe_action = udes
        else:
            # print("success")
            safe_action = res.x

        a_n = safe_action[0:2]
        a_n[0] = safe_action[0] / v_max
        a_n[1] = safe_action[1] / w_max

        # print(action_n, "\t", a_n)
        return a_n

    def reset(self):
        # reset world
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n = []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
        return obs_n

    # get info used for benchmarking
    def _get_info(self, agent):
        if self.info_callback is None:
            return {}
        return self.info_callback(agent, self.world)

    # get observation for a particular agent
    def _get_obs(self, agent):
        if self.observation_callback is None:
            return np.zeros(0)
        return self.observation_callback(agent, self.world)

    # get dones for a particular agent
    # unused right now -- agents are allowed to go beyond the viewing screen
    def _get_done(self, agent):
        if self.done_callback is None:
            return False
        return self.done_callback(agent, self.world)

    # get reward for a particular agent
    def _get_reward(self, agent):
        # print("调用environment_get_reward函数")
        if self.reward_callback is None:
            return 0.0
        return self.reward_callback(agent, self.world)

    # set env action for a particular agent
    def _set_action(self, action, agent):
        # 根据动力学模型更新控制率
        agent.action.u = np.zeros(self.world.dim_p)
        agent.action.c = np.zeros(self.world.dim_c)
        # process action

        if agent.movable:
            # 采用做差的方式进行更新，是因为采用Relu网络得到的输出值域在[0,+inf)
            agent.action.u[0] = abs(action[0]) * agent.max_speed  # miu:线性加速度
            agent.action.u[1] = action[1] * agent.max_angle_speed  # omega:角加速度

    # reset rendering assets
    def _reset_render(self):
        self.render_geoms = None
        self.render_geoms_xform = None

    def render(self, mode="human"):
        for i in range(len(self.viewers)):
            if self.viewers[i] is None:
                # import rendering only if we need it (and don't import for headless machines)
                from envs.coverage import rendering
                self.viewers[i] = rendering.Viewer(700, 700)
            else:
                pass
        self.render_geoms = None
        # create rendering geometry创造render的显存
        if self.render_geoms is None:
            # import rendering only if we need it (and don't import for headless machines)
            from envs.coverage import rendering
            self.render_geoms = []
            self.render_geoms_xform = []
            # 1. 绘制智能体的位置和目标点的位置
            for entity in self.world.entities:
                geom = rendering.make_circle(entity.size)
                xform = rendering.Transform()
                if 'agent' in entity.name:
                    geom.set_color(*entity.color, alpha=0.5)
                # elif "obstacle" in entity.name:
                #     geom.set_color(0, 1, 0)
                else:
                    geom.set_color(*entity.color)
                geom.add_attr(xform)
                self.render_geoms.append(geom)
                self.render_geoms_xform.append(xform)
            # 2. 绘制智能体的扇形覆盖范围
            for agent in self.world.agents:
                geom_cover = rendering.make_conical(agent.r_cover, np.radians(agent.angle_cover))  # 画扇形
                xform = rendering.Transform()
                geom_cover.set_color(*agent.cover_color, alpha=0.15)
                geom_cover.add_attr(xform)
                self.render_geoms.append(geom_cover)
                self.render_geoms_xform.append(xform)
            # 3. 绘制智能体的扇形遮挡区域
            for agent in self.world.agents:
                agent.view_vertices = None
                agent.update_boundary_vertices(self.world.obstacles)
                geom_view = rendering.make_polygon(agent.view_vertices, filled=True)
                xform = rendering.Transform()
                geom_view.set_color(0.6, 0.6, 0.0, 0.5)
                geom_view.add_attr(xform)
                self.render_geoms.append(geom_view)
                self.render_geoms_xform.append(xform)

            # 4. 将图像加入显示self.viewers中
            for viewer in self.viewers:
                viewer.geoms = []
                for geom in self.render_geoms:
                    viewer.add_geom(geom)
        ##################################################################
        # 新增代码, 显示目标点的覆盖进度
        for geom, entity in zip(self.render_geoms, self.world.entities):
            if 'agent' in entity.name:
                geom.set_color(*entity.color, alpha=0.5)
            # elif "obstacle" in entity.name:
            #     geom.set_color(0.5, 0.16, 0.16)
            else:
                geom.set_color(*entity.color)

        results = []
        for i in range(len(self.viewers)):  # self.viewers为智能体的数目
            cam_range = 1.5
            if self.shared_viewer:
                pos = np.zeros(self.world.dim_p)
            else:
                pos = self.agents[i].state.p_pos
            self.viewers[i].set_bounds(pos[0] - cam_range, pos[0] + cam_range, pos[1] - cam_range, pos[1] + cam_range)

            # update geometry positions
            # 1 绘制实体的位置
            for e, entity in enumerate(self.world.entities):
                self.render_geoms_xform[e].set_translation(*entity.state.p_pos)

            # 2. 绘制智能体的扇形覆盖区域
            for e, agent in enumerate(self.agents):
                self.render_geoms_xform[e + len(self.world.entities)].set_translation(agent.state.p_pos[0],
                                                                                      agent.state.p_pos[1])
                self.render_geoms_xform[e + len(self.world.entities)].set_rotation(
                    math.radians(agent.state.p_angle))  # 注意这里使用弧度作为偏转角

            # 绘制通信链路
            # for a, ag_a in enumerate(self.agents):
            #     for b, ag_b in enumerate(self.agents):
            #         if b > a and np.linalg.norm(ag_a.state.p_pos - ag_b.state.p_pos) < ag_a.r_comm:
            #             self.viewers[i].draw_line(ag_a.state.p_pos, ag_b.state.p_pos)

            # 框
            self.viewers[i].draw_line([-1, -1], [1, -1])
            self.viewers[i].draw_line([-1, 1], [1, 1])
            self.viewers[i].draw_line([-1, -1], [-1, 1])
            self.viewers[i].draw_line([1, 1], [1, -1])

            # self.viewers[i].draw_line([0.9, 1], [0.9, -1])

            # render to display or array
            results.append(self.viewers[i].render(return_rgb_array=(mode == 'rgb_array')))

        return results

    # create receptor field locations in local coordinate frame
    def _make_receptor_locations(self, agent):
        # print("调用environment__make_receptor_locations")
        receptor_type = 'polar'
        range_min = 0.05 * 2.0
        range_max = 1.00
        dx = []
        # circular receptive field
        if receptor_type == 'polar':
            for angle in np.linspace(-np.pi, +np.pi, 8, endpoint=False):
                for distance in np.linspace(range_min, range_max, 3):
                    dx.append(distance * np.array([np.cos(angle), np.sin(angle)]))
            # add origin
            dx.append(np.array([0.0, 0.0]))
        # grid receptive field
        if receptor_type == 'grid':
            for x in np.linspace(-range_max, +range_max, 5):
                for y in np.linspace(-range_max, +range_max, 5):
                    dx.append(np.array([x, y]))
        return dx


# vectorized wrapper for a batch of multi-agent environments
# assumes all environments have the same observation and action space
class BatchMultiAgentEnv(gym.Env):
    metadata = {
        'runtime.vectorized': True,
        'render.modes': ['human', 'rgb_array']
    }

    def __init__(self, env_batch):
        print("调用environment_BatchMultiAgentEnv类")
        self.env_batch = env_batch

    @property
    def n(self):
        return np.sum([env.n for env in self.env_batch])

    @property
    def action_space(self):
        return self.env_batch[0].action_space

    @property
    def observation_space(self):
        return self.env_batch[0].observation_space

    def step(self, action_n, time):
        print("ba_step")
        obs_n = []
        reward_n = []
        done_n = []
        info_n = {'n': []}
        i = 0
        for env in self.env_batch:
            obs, reward, done, _ = env.step(action_n[i:(i + env.n)], time)
            i += env.n
            obs_n += obs
            # reward = [r / len(self.env_batch) for r in reward]
            reward_n += reward
            done_n += done
        return obs_n, reward_n, done_n, info_n

    def reset(self):
        print("bat_reset")
        obs_n = []
        for env in self.env_batch:
            obs_n += env.reset()
        return obs_n

    # render environment
    def render(self, mode='human', close=True):
        print("bat_render")
        results_n = []
        for env in self.env_batch:
            results_n += env.render(mode, close)
        return results_n
