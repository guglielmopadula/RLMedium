# 🐶 Q-Learning: Dog Fetch

An interactive reinforcement learning simulation where a dog learns to fetch a stick using Q-learning.

![demo](https://img.shields.io/badge/algorithm-Q--learning-00d4aa)

## What it does

A dog (agent) on a 10×10 grid learns to:
1. **Find** the stick 🦴
2. **Pick it up**
3. **Bring it back** to the owner 🧑
4. **Drop it** at the owner's feet

Watch it go from random wandering (Episode 0) to efficient fetching (Episode 299).

## MDP Formulation

| Component | Details |
|---|---|
| **State** | `(dogX, dogY, stickX, stickY, hasStick)` — ~20,000 theoretical, ~5,000 visited |
| **Actions** | `up`, `down`, `left`, `right`, `pickup`, `drop` |
| **Rewards** | +50 deliver, +15 pickup, −0.5/step, −2 invalid, −10 bad drop, ±1.5 distance shaping |
| **Transitions** | Fully deterministic |
| **Algorithm** | Q-learning (α=0.15, γ=0.95, ε-greedy with linear decay) |

## Quick Start

Requires **Node.js ≥ 18**.

```bash
git clone https://github.com/YOUR_USERNAME/dog-fetch-rl.git
cd dog-fetch-rl
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## Features

- ▶️ Play/pause episode playback with adjustable speed
- 🔄 Retrain with new random seeds
- 📈 Live training reward curve
- 📥 Export GIFs of the first and last episodes
- Jump between recorded episodes to see learning progression

## Project Structure

```
dog-fetch-rl/
├── index.html
├── package.json
├── vite.config.js
└── src/
    ├── main.jsx
    └── App.jsx      ← all RL logic + UI + GIF encoder
```

## Build for Production

```bash
npm run build
npm run preview
```

## License

MIT
