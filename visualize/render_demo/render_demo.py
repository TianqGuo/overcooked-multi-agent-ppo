"""
Renders a trained PPO checkpoint playing one episode of an Overcooked layout
into PNG frames + an animated GIF, using the same
NNPolicy / AgentEvaluator / StateVisualizer pipeline as
p3_fall_2023/OvercookedStudentNotebook.ipynb's StudentPolicy (cells 4-5) --
wired to a real trained PPOAgent instead of that notebook's random-action
placeholder. For Requirements.md 4.3's video deliverable ("a demo recording
of your agent in action").

Pure inference on an existing checkpoint -- no training/retraining involved.
"""
import argparse
from pathlib import Path

from overcooked_ai_py.agents.agent import AgentFromPolicy, AgentPair, NNPolicy
from overcooked_ai_py.agents.benchmarking import AgentEvaluator
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer
from PIL import Image

from envs.wrapper.overcooked_env import HORIZON, REQUIRED_LAYOUTS
from ppo.agent.ppo_agent import PPOAgent


class TrainedPolicy(NNPolicy):
    """Adapts a loaded PPOAgent to the NNPolicy interface AgentFromPolicy
    requires: multi_state_policy(states, agent_indices) -> a list of
    per-state action-probability vectors (not sampled actions -- AgentFromPolicy
    samples from these itself). Mirrors the notebook's StudentPolicy.state_policy,
    including its two-step featurize-then-forward pattern, but backed by our
    trained network.
    """

    def __init__(self, agent, base_env):
        super().__init__()
        self.agent = agent
        self.base_env = base_env

    def state_policy(self, state, agent_index):
        featurized_state = self.base_env.featurize_state_mdp(state)
        obs = featurized_state[agent_index]
        return self.agent.action_probs(obs, agent_index)

    def multi_state_policy(self, states, agent_indices):
        return [
            self.state_policy(state, agent_index)
            for state, agent_index in zip(states, agent_indices)
        ]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", required=True, choices=REQUIRED_LAYOUTS)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--results-dir", type=str, default=None)
    p.add_argument("--gif-duration-ms", type=int, default=250,
                    help="milliseconds per frame in the output GIF")
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def main():
    args = parse_args()

    results_dir = Path(args.results_dir or f"results/visualize/{args.layout}")
    results_dir.mkdir(parents=True, exist_ok=True)
    img_dir = results_dir / "frames"

    agent = PPOAgent.from_checkpoint(args.checkpoint, device=args.device)

    ae = AgentEvaluator.from_layout_name(
        {"layout_name": args.layout}, {"horizon": HORIZON}
    )
    policy = TrainedPolicy(agent, ae.env)
    agent_pair = AgentPair(AgentFromPolicy(policy), AgentFromPolicy(policy))

    trajs = ae.evaluate_agent_pair(agent_pair, num_games=1)
    print(f"Evaluated 1 episode on {args.layout}")

    StateVisualizer().display_rendered_trajectory(
        trajs, img_directory_path=str(img_dir), ipython_display=False
    )
    print(f"Frames saved to {img_dir}")

    frame_paths = sorted(img_dir.glob("*.png"), key=lambda p: int(p.stem))
    images = [Image.open(p).convert("RGBA") for p in frame_paths]
    gif_path = results_dir / "demo.gif"
    images[0].save(
        gif_path, save_all=True, append_images=images[1:],
        optimize=False, duration=args.gif_duration_ms, loop=0,
    )
    print(f"GIF saved to {gif_path}")


if __name__ == "__main__":
    main()
