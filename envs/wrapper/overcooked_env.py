"""Shared helpers for building the Overcooked-v0 gym env and aligning rewards.

Section 2.5 of Requirements.md warns that `both_agent_obs` returned by
env.step()/env.reset() is already reordered by env.agent_idx (randomized each
episode), but anything else in the `info` dict -- including
`shaped_r_by_agent` -- is NOT. Any info-dict value used for training must be
reordered the same way `both_agent_obs` is, or shaped-reward credit gets
assigned to the wrong agent roughly half the time.
"""

import gym
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

REQUIRED_LAYOUTS = ["cramped_room", "coordination_ring", "counter_circuit_o_1order"]

# Fixed per Section 2.2: episodes are truncated at 400 timesteps, and the
# assignment prohibits increasing this horizon.
HORIZON = 400

# Default shaped-reward data structure from the student notebook (Section 2.1
# recommends reward shaping to make the task tractable). Kept fixed across
# layouts per the "single approach" constraint in Section 2.1.
DEFAULT_REWARD_SHAPING = {
    "PLACEMENT_IN_POT_REW": 3,
    "DISH_PICKUP_REWARD": 3,
    "SOUP_PICKUP_REWARD": 5,
}


def make_env(layout, use_reward_shaping=True, horizon=HORIZON):
    """Build a single Overcooked-v0 gym env for the given layout name."""
    reward_shaping = (
        DEFAULT_REWARD_SHAPING
        if use_reward_shaping
        else {k: 0 for k in DEFAULT_REWARD_SHAPING}
    )
    mdp = OvercookedGridworld.from_layout_name(
        layout, rew_shaping_params=reward_shaping
    )
    base_env = OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0)
    return gym.make(
        "Overcooked-v0", base_env=base_env, featurize_fn=base_env.featurize_state_mdp
    )


def aligned_shaped_rewards(env, info):
    """Return (shaped_r_agent0, shaped_r_agent1) aligned to both_agent_obs order."""
    shaped = info["shaped_r_by_agent"]
    if env.agent_idx == 1:
        shaped = shaped[::-1]
    return shaped[0], shaped[1]


def step_both_agents(env, action0, action1, use_reward_shaping=True, shaping_weight=1.0):
    """
    Step the env with actions given in both_agent_obs order (action0 acts on
    the agent whose observation is obs["both_agent_obs"][0]) and return
    per-agent rewards in that same aligned order.

    The team reward `R` (sparse, +20 per delivered soup) is identical for
    both agents and needs no reordering -- only the shaped component does.
    """
    obs, team_reward, done, info = env.step([action0, action1])
    obs0, obs1 = obs["both_agent_obs"]
    if use_reward_shaping:
        shaped0, shaped1 = aligned_shaped_rewards(env, info)
    else:
        shaped0, shaped1 = 0.0, 0.0
    reward0 = team_reward + shaping_weight * shaped0
    reward1 = team_reward + shaping_weight * shaped1
    return obs0, obs1, reward0, reward1, team_reward, done, info


def episode_event_counts(info):
    """
    Pull the built-in per-agent event counters (Section 3's example metrics:
    dish pickups/drops, soup deliveries/drops, onion pickups/drops, ...) out
    of the info dict on the terminal step of an episode.

    Returns {event_name: [count_agent0, count_agent1]} in raw p0/p1 order.
    Event *counts* aggregated over a whole episode (unlike per-step shaped
    reward) don't need agent_idx realignment for run-level analysis, since we
    only ever sum/compare them across many episodes, not attribute them to a
    single timestep's action.
    """
    game_stats = info["episode"]["ep_game_stats"]
    counts = {}
    for key, per_agent_lists in game_stats.items():
        if (
            isinstance(per_agent_lists, list)
            and len(per_agent_lists) == 2
            and all(isinstance(x, list) for x in per_agent_lists)
        ):
            counts[key] = [len(per_agent_lists[0]), len(per_agent_lists[1])]
    return counts
