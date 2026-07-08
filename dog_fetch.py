"""
Q-Learning: Dog Learns to Fetch a Stick
Renders an MP4 video of the dog learning over episodes.

Requirements:
    pip install matplotlib numpy

Usage:
    python dog_fetch_rl.py
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation

# ── Config ──────────────────────────────────────────────────────
GRID = 10
OWNER = (5, 5)
ACTIONS = ["up", "down", "left", "right", "pickup", "drop"]
DELTAS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
LR = 0.15
GAMMA = 0.95
EPISODES = 300
MAX_STEPS = 120
# Episodes to record for the video (early → late)
RECORD_EPS = [0, 1, 2, 5, 10, 30, 60, 100, 150, 200, 299]


# ── Environment ─────────────────────────────────────────────────
def state_key(s):
    return (s["dx"], s["dy"], s["sx"], s["sy"], s["has"])


def step(state, action):
    dx, dy, sx, sy, has = state["dx"], state["dy"], state["sx"], state["sy"], state["has"]
    reward = -0.5
    done = False

    if action == "pickup":
        if not has and dx == sx and dy == sy:
            has = True
            reward = 15
        else:
            reward = -2
    elif action == "drop":
        if has and dx == OWNER[0] and dy == OWNER[1]:
            has = False
            sx, sy = OWNER
            reward = 50
            done = True
        elif has:
            has = False
            sx, sy = dx, dy
            reward = -10
        else:
            reward = -2
    else:
        ddx, ddy = DELTAS[action]
        nx, ny = max(0, min(GRID - 1, dx + ddx)), max(0, min(GRID - 1, dy + ddy))
        # Distance shaping
        tx, ty = (OWNER if has else (sx, sy))
        old_d = abs(dx - tx) + abs(dy - ty)
        new_d = abs(nx - tx) + abs(ny - ty)
        reward += (old_d - new_d) * 1.5
        dx, dy = nx, ny
        if has:
            sx, sy = nx, ny

    return {"dx": dx, "dy": dy, "sx": sx, "sy": sy, "has": has}, reward, done


# ── Q-Learning ──────────────────────────────────────────────────
Q = {}


def get_q(key, a):
    return Q.get(key, {}).get(a, 0.0)


def best_action(key):
    return max(ACTIONS, key=lambda a: get_q(key, a))


def train():
    reward_history = []
    recorded = {}  # ep_num -> list of frames

    for ep in range(EPISODES):
        state = {
            "dx": random.randint(0, GRID - 1),
            "dy": random.randint(0, GRID - 1),
            "sx": random.randint(0, GRID - 1),
            "sy": random.randint(0, GRID - 1),
            "has": False,
        }
        eps = max(0.05, 1 - ep / (EPISODES * 0.6))
        frames = [dict(state)]
        total_r = 0

        for _ in range(MAX_STEPS):
            key = state_key(state)
            action = random.choice(ACTIONS) if random.random() < eps else best_action(key)
            nxt, r, done = step(state, action)
            total_r += r

            nk = state_key(nxt)
            old = get_q(key, action)
            best_nxt = max(get_q(nk, a) for a in ACTIONS)
            Q.setdefault(key, {})[action] = old + LR * (r + GAMMA * best_nxt - old)

            state = nxt
            frames.append({**state, "action": action, "reward": r})
            if done:
                break

        reward_history.append(total_r)
        if ep in RECORD_EPS:
            recorded[ep] = frames

    return recorded, reward_history


# ── Rendering ───────────────────────────────────────────────────
def render_video(recorded, reward_history):
    fig, (ax_park, ax_chart) = plt.subplots(1, 2, figsize=(12, 5.5),
                                             gridspec_kw={"width_ratios": [1, 0.8]})
    fig.patch.set_facecolor("#1a1a2e")

    # Build flat frame list with episode labels
    all_frames = []
    for ep_num in sorted(recorded):
        frames = recorded[ep_num]
        for i, f in enumerate(frames):
            all_frames.append((ep_num, i, len(frames), f))
        # Pause on last frame
        for _ in range(8):
            all_frames.append((ep_num, len(frames) - 1, len(frames), frames[-1]))

    # Precompute reward chart data
    window = 15
    avg_rewards = []
    for i in range(len(reward_history)):
        sl = reward_history[max(0, i - window):i + 1]
        avg_rewards.append(sum(sl) / len(sl))

    def draw(idx):
        ep_num, frame_i, total_frames, f = all_frames[idx]

        # ── Park ──
        ax_park.clear()
        ax_park.set_facecolor("#4a7c4a")
        ax_park.set_xlim(-0.5, GRID - 0.5)
        ax_park.set_ylim(GRID - 0.5, -0.5)
        ax_park.set_aspect("equal")
        ax_park.set_xticks([])
        ax_park.set_yticks([])
        ax_park.set_title(
            f"Episode {ep_num}  |  Step {frame_i}/{total_frames - 1}",
            color="#00d4aa", fontsize=13, fontweight="bold", pad=8,
        )

        # Checkerboard
        for x in range(GRID):
            for y in range(GRID):
                c = "#4a7c4a" if (x + y) % 2 == 0 else "#437143"
                ax_park.add_patch(patches.Rectangle((x - 0.5, y - 0.5), 1, 1, fc=c, ec="none"))

        # Owner
        ax_park.text(OWNER[0], OWNER[1], "🧑", ha="center", va="center", fontsize=22)

        # Stick
        if not f["has"]:
            ax_park.text(f["sx"], f["sy"], "🦴", ha="center", va="center", fontsize=16)

        # Dog
        emoji = "🐕" if f["has"] else "🐶"
        ax_park.text(f["dx"], f["dy"], emoji, ha="center", va="center", fontsize=22)

        # Info box
        info = f"Has stick: {'Yes' if f['has'] else 'No'}"
        if "action" in f:
            info += f"  |  Action: {f['action']}  |  R: {f['reward']:+.1f}"
        ax_park.text(GRID / 2, GRID + 0.1, info, ha="center", va="top",
                     fontsize=9, color="#cccccc",
                     bbox=dict(fc="#1a1a2e", ec="#2a2a3e", boxstyle="round,pad=0.3"))

        # ── Reward chart ──
        ax_chart.clear()
        ax_chart.set_facecolor("#1a1a2e")
        ax_chart.plot(reward_history, color="#555555", lw=0.5, alpha=0.6)
        ax_chart.plot(avg_rewards, color="#00d4aa", lw=2)
        # Marker for current episode
        if ep_num < len(reward_history):
            ax_chart.axvline(ep_num, color="#ff6b6b", lw=1, ls="--", alpha=0.7)
            ax_chart.plot(ep_num, reward_history[ep_num], "o", color="#ff6b6b", ms=6)
        ax_chart.set_title("Training Curve", color="#00d4aa", fontsize=13, fontweight="bold", pad=8)
        ax_chart.set_xlabel("Episode", color="#888888", fontsize=10)
        ax_chart.set_ylabel("Total Reward", color="#888888", fontsize=10)
        ax_chart.tick_params(colors="#666666", labelsize=8)
        for spine in ax_chart.spines.values():
            spine.set_color("#333")

    print(f"Rendering {len(all_frames)} frames...")
    anim = FuncAnimation(fig, draw, frames=len(all_frames), interval=80, repeat=False)
    plt.tight_layout()

    filename = "dog_fetch_rl.mp4"
    try:
        anim.save(filename, writer="ffmpeg", fps=12, dpi=100)
        print(f"✅ Saved: {filename}")
    except Exception:
        filename = "dog_fetch_rl.gif"
        anim.save(filename, writer="pillow", fps=12, dpi=80)
        print(f"✅ Saved: {filename}  (install ffmpeg for MP4)")

    plt.close()


# ── Main ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Training Q-learning agent (300 episodes)...")
    recorded, reward_history = train()
    print(f"Training done. Q-table: {len(Q)} states. Rendering video...")
    render_video(recorded, reward_history)
