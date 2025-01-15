from envs.coverage import scenarios
from envs.coverage.environment import MultiAgentEnv


def make_env(arglist):
    """
    create the environment from script
    """
    if arglist.env_name == "coverage":
        scenario_name = arglist.scenario_name
        scenario = scenarios.load(scenario_name + ".py").Scenario(arglist=arglist)
        world = scenario.make_world()
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation,
                               done_callback=scenario.done)
        return env

