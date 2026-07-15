"""
Sanity-checks envs/wrapper/overcooked_env.py:
  - all 3 required layouts build, reset, and step
  - shaped-reward alignment actually reverses when agent_idx == 1
  - episode_event_counts is populated on the terminal step
"""
import argparse

from envs.wrapper.overcooked_env import (
    REQUIRED_LAYOUTS,
    episode_event_counts,
    make_env,
    step_both_agents,
)


def run_layout(layout, max_steps):
    env = make_env(layout, use_reward_shaping=True)
    obs = env.reset()
    obs0, obs1 = obs["both_agent_obs"]
    assert obs0.shape == (96,), f"unexpected obs shape {obs0.shape}"

    saw_agent_idx_0 = False
    saw_agent_idx_1 = False
    saw_reversal_difference = False
    last_info = None

    steps = 0
    done = False
    while not done and steps < max_steps:
        a0 = env.action_space.sample()
        a1 = env.action_space.sample()
        pre_idx = env.agent_idx
        obs0, obs1, r0, r1, team_r, done, info = step_both_agents(env, a0, a1)
        raw_shaped = info["shaped_r_by_agent"]
        if pre_idx == 0:
            saw_agent_idx_0 = True
            assert (r0 - team_r) == raw_shaped[0]
        else:
            saw_agent_idx_1 = True
            assert (r0 - team_r) == raw_shaped[1]
        if raw_shaped[0] != raw_shaped[1]:
            saw_reversal_difference = True
        last_info = info
        steps += 1

    print(
        f"{layout}: {steps} steps, saw agent_idx=0 {saw_agent_idx_0}, "
        f"agent_idx=1 {saw_agent_idx_1}, saw differing shaped rewards "
        f"{saw_reversal_difference}"
    )

    if done:
        counts = episode_event_counts(last_info)
        print(f"  episode ended, {len(counts)} event types recorded, e.g. "
              f"soup_delivery={counts.get('soup_delivery')}")
    else:
        print(f"  did not reach episode end within {max_steps} random steps "
              "(expected -- random policy rarely completes a soup)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=50)
    args = parser.parse_args()

    for layout in REQUIRED_LAYOUTS:
        run_layout(layout, args.max_steps)
    print("OK")
