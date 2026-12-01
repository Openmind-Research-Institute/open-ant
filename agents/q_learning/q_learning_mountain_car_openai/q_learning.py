import argparse
import glob
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from mountain_car import MountainCarEnv

# Same observation bins for both sims, so a Q-table trained in sim 1 indexes sim 2.
DISCRETE_OBSERVATION_SPACE_SIZE = [20, 20]
LEARNING_RATE = 0.1
EPISODES = 20_000
MAX_STEPS = 200
# Plot saves and the real-time render both pause training, so keep them rare.
SAVE_EVERY = 5000
EPSILON_START = 0.5
EPSILON_DECAY_START = 1

# sim 2 physics. These match sim 1, so a loaded Q-table is a solution for both.
SIM2_FORCE = 0.001 * 2
SIM2_GRAVITY = 0.0025


def get_discrete_state(state, env, window):
    discrete_state = (state - env.observation_space.low) / window
    # The upper bound maps to bin 20, which is outside the 20-bin table.
    discrete_state = np.clip(
        discrete_state, 0, np.array(DISCRETE_OBSERVATION_SPACE_SIZE) - 1)
    return tuple(discrete_state.astype(np.int64))


def new_q_table(env):
    return np.random.uniform(
        low=-2, high=0, size=(DISCRETE_OBSERVATION_SPACE_SIZE + [env.action_space.n]))


def gamma_tag(gamma):
    return f"{float(gamma):.2f}"


def make_run_dir():
    date = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", f"q_learning_{date}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"run directory {run_dir}")
    return run_dir


def save_return_plot(returns_sim1, returns_sim2=None, gamma=None, show=False, run_dir="."):
    fig, ax = plt.subplots(figsize=(8, 4))
    phases = [("sim 1", np.asarray(returns_sim1, dtype=np.float64), 0)]
    if returns_sim2 is not None:
        phases.append((
            "sim 2",
            np.asarray(returns_sim2, dtype=np.float64),
            len(returns_sim1),
        ))
        ax.axvline(len(returns_sim1), color="0.4", linestyle="--", label="load Q into sim 2")

    window = 100
    for label, returns, offset in phases:
        x = np.arange(offset, offset + len(returns))
        ax.plot(x, returns, color="0.75", linewidth=0.5)
        if len(returns) >= window:
            smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
            ax.plot(x[window - 1:], smoothed, label=f"{label} {window}-episode mean")

    ax.set_xlabel("episode")
    ax.set_ylabel("return")
    title = "Mountain Car Q-learning"
    if gamma is not None:
        title += f" (gamma={gamma})"
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    name = "q_learning_return.png" if gamma is None else f"q_learning_return_gamma{gamma_tag(gamma)}.png"
    path = os.path.join(run_dir, name)
    fig.savefig(path, dpi=150)
    print(f"saved {path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def train(env, gamma, episodes=EPISODES, q_table=None, label="sim", render_every=SAVE_EVERY,
          save_every=SAVE_EVERY, epsilon=None, on_checkpoint=None):
    """Run Q-learning for `episodes`. Pass `q_table` to keep learning from a saved table.

    `epsilon=None` starts exploration at EPSILON_START and decays it. A loaded table
    should pass the epsilon it finished with, so sim 2 does not go back to random actions.
    """
    if q_table is None:
        q_table = new_q_table(env)
    else:
        q_table = np.array(q_table, copy=True)

    window = (env.observation_space.high - env.observation_space.low) / DISCRETE_OBSERVATION_SPACE_SIZE
    fresh_exploration = epsilon is None
    if fresh_exploration:
        epsilon = EPSILON_START
    end_decay = episodes // 2
    if fresh_exploration and end_decay > EPSILON_DECAY_START:
        epsilon_decay_value = epsilon / (end_decay - EPSILON_DECAY_START)
    else:
        epsilon_decay_value = 0.0

    episode_returns = []
    progress = tqdm(range(episodes), desc=f"{label}  gamma {gamma}")
    for ep in progress:
        render = render_every and ep % render_every == 0
        env.render_mode = "human" if render else None

        state, _ = env.reset()
        discrete_state = get_discrete_state(state, env, window)
        steps = 0
        episode_return = 0.0
        done = False

        while not done:
            if np.random.random() > epsilon:
                # 0 pushes left, 1 does nothing, 2 pushes right.
                action = np.argmax(q_table[discrete_state])
            else:
                action = np.random.randint(0, env.action_space.n)

            new_state, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            episode_return += reward
            done = terminated or truncated or steps >= MAX_STEPS
            new_discrete_state = get_discrete_state(new_state, env, window)

            if not done:
                max_future_q = np.max(q_table[new_discrete_state])
                current_q = q_table[discrete_state + (action, )]
                new_q = (1 - LEARNING_RATE) * current_q + LEARNING_RATE * (reward + gamma * max_future_q)
                q_table[discrete_state + (action, )] = new_q
            elif new_state[0] >= env.unwrapped.goal_position:
                progress.write(f"Goal reached at {label} episode {ep}")
                q_table[discrete_state + (action, )] = 0

            discrete_state = new_discrete_state

        episode_returns.append(episode_return)
        recent = episode_returns[-100:]
        progress.set_postfix(
            ret=f"{episode_return:.0f}", avg=f"{np.mean(recent):.0f}", eps=f"{epsilon:.3f}")

        if epsilon_decay_value and end_decay >= ep >= EPSILON_DECAY_START:
            epsilon = max(0.0, epsilon - epsilon_decay_value)

        if on_checkpoint is not None and save_every and (ep + 1) % save_every == 0:
            on_checkpoint(episode_returns)

    env.close()
    return q_table, episode_returns


def plot_run(run_dir, show=False):
    """Plot every gamma saved in a run folder on one set of axes."""
    sim1_paths = sorted(glob.glob(os.path.join(run_dir, "returns_sim1_gamma*.npy")))
    if not sim1_paths:
        raise FileNotFoundError(f"no returns in {run_dir}")

    fig, ax = plt.subplots(figsize=(8, 4))
    window = 100
    switch = None
    for sim1_path in sim1_paths:
        tag = os.path.basename(sim1_path)[len("returns_sim1_gamma"):-len(".npy")]
        sim1 = np.load(sim1_path)
        sim2_path = os.path.join(run_dir, f"returns_sim2_gamma{tag}.npy")
        phases = [(sim1, 0)]
        if os.path.exists(sim2_path):
            phases.append((np.load(sim2_path), len(sim1)))
        if switch is None:
            switch = len(sim1)

        color = None
        for returns, offset in phases:
            returns = np.asarray(returns, dtype=np.float64)
            x = np.arange(offset, offset + len(returns))
            if len(returns) >= window:
                smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
                line, = ax.plot(
                    x[window - 1:], smoothed, color=color,
                    label=f"gamma {tag}" if color is None else None,
                )
                color = line.get_color()
            else:
                line, = ax.plot(x, returns, color=color, label=f"gamma {tag}" if color is None else None)
                color = line.get_color()

    if switch is not None:
        ax.axvline(switch, color="0.4", linestyle="--", label="load Q into sim 2")
    ax.set_xlabel("episode")
    ax.set_ylabel("return")
    ax.set_title("Mountain Car Q-learning")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(run_dir, "q_learning_return_gammas.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return path


def run_transfer(gamma, episodes=EPISODES, render_every=None, save_every=SAVE_EVERY, run_dir=None, show=True):
    """Train in sim 1, save the Q-table, then keep learning in sim 2 with the same gamma."""
    if run_dir is None:
        run_dir = make_run_dir()
    os.makedirs(run_dir, exist_ok=True)
    tag = gamma_tag(gamma)
    with open(os.path.join(run_dir, f"config_gamma{tag}.json"), "w") as f:
        json.dump({
            "gamma": gamma,
            "episodes": episodes,
            "learning_rate": LEARNING_RATE,
            "max_steps": MAX_STEPS,
            "epsilon_start": EPSILON_START,
            "sim2_force": SIM2_FORCE,
            "sim2_gravity": SIM2_GRAVITY,
            "discrete_bins": DISCRETE_OBSERVATION_SPACE_SIZE,
        }, f, indent=2)

    print(f"sim 1  gamma={gamma}")
    env_sim_1 = MountainCarEnv()
    returns_sim2 = []

    def checkpoint(returns_sim1):
        save_return_plot(returns_sim1, returns_sim2 or None, gamma=gamma, run_dir=run_dir)

    q_table, returns_sim1 = train(
        env_sim_1, gamma, episodes=episodes, label="sim 1", render_every=render_every,
        save_every=save_every, on_checkpoint=checkpoint,
    )

    q_path = os.path.join(run_dir, f"q_table_sim1_gamma{tag}.npy")
    np.save(q_path, q_table)
    np.save(os.path.join(run_dir, f"returns_sim1_gamma{tag}.npy"), np.asarray(returns_sim1))
    print(f"saved {q_path}")

    print(f"sim 2  gamma={gamma}  gravity={SIM2_GRAVITY}")
    q_table = np.load(q_path)
    env_sim_2 = MountainCarEnv(force=SIM2_FORCE, gravity=SIM2_GRAVITY)

    def checkpoint_sim2(latest):
        np.save(os.path.join(run_dir, f"returns_sim2_gamma{tag}.npy"), np.asarray(latest))
        save_return_plot(returns_sim1, latest, gamma=gamma, run_dir=run_dir)

    # Sim 1 has already decayed epsilon to 0. Keep that, or the random actions
    # miss the goal and the updates wipe the loaded table.
    q_table, returns_sim2 = train(
        env_sim_2, gamma, episodes=episodes, q_table=q_table, label="sim 2",
        render_every=render_every, save_every=save_every, epsilon=0.0,
        on_checkpoint=checkpoint_sim2,
    )
    np.save(os.path.join(run_dir, f"q_table_sim2_gamma{tag}.npy"), q_table)
    np.save(os.path.join(run_dir, f"returns_sim2_gamma{tag}.npy"), np.asarray(returns_sim2))
    save_return_plot(returns_sim1, returns_sim2, gamma=gamma, show=show, run_dir=run_dir)
    return q_table, returns_sim1, returns_sim2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--plot", metavar="RUN_DIR", default=None, help="plot every gamma already saved in this folder")
    args = parser.parse_args()
    if args.plot:
        plot_run(args.plot, show=not args.no_show)
    else:
        run_dir = args.run_dir or make_run_dir()
        run_transfer(gamma=args.gamma, run_dir=run_dir, show=not args.no_show)
