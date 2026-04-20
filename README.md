# RL Text-Game Agent
### Implementation of *Wang et al., IJCSIT 2025*

---

## Architecture

```
Game Text
   │
   ▼
┌─────────────────────┐
│   TextEncoder        │  Transformer (Sec 3.1)
│   token_ids → state  │
└────────┬────────────┘
         │  state vector
    ┌────┴──────┐
    │           │
    ▼           ▼
┌──────────┐ ┌──────────────┐
│  Policy  │ │  ValueNet    │  (Sec 4 & 4.2)
│  π(a|s)  │ │  V(s)        │
└────┬─────┘ └──────┬───────┘
     │  action       │  baseline
     └───────┬───────┘
             │  advantage A = G − V(s)
             ▼
     Policy Gradient Update
     ∇J = E[log π(a|s) · A]

         +
┌─────────────────────┐
│   WorldModel         │  (Sec 3.1)
│   (s,a) → s'         │
│   Trained via PER    │  Prioritised Replay (Sec 5.1)
└─────────────────────┘
```

---

## Files

| File | Description |
|------|-------------|
| `agent.py` | All neural networks + RLTextGameAgent class |
| `train.py` | Demo environment + training/evaluation loop |
| `requirements.txt` | Python dependencies |

---

## Quick Start

```bash
pip install -r requirements.txt
python train.py
```

Expected output (500 episodes):
```
Ep   50 | AvgReward  -0.45 | WinRate   4.0% | ...
Ep  100 | AvgReward  +1.23 | WinRate  18.0% | ...
Ep  500 | AvgReward  +8.90 | WinRate  82.0% | ...
```

---

## Key Components

### 1. TextEncoder (`agent.py`)
Transformer encoder that converts raw game text into a state vector.
Swap `nn.Embedding` for a frozen pre-trained model (e.g. `sentence-transformers`) for production use.

### 2. WorldModel (`agent.py`)
MLP that predicts next-state given (state, action).
Trained from prioritised replay experience.

### 3. PolicyNetwork + ValueNetwork (`agent.py`)
Actor-Critic pair implementing REINFORCE with advantage baseline.
Advantage = G_t − V(s_t) reduces gradient variance (Sec 4.2).

### 4. PrioritisedReplayBuffer (`agent.py`)
Proportional PER (α=0.6) for stable world-model training (Sec 5.1).

### 5. TreasureHuntEnv (`train.py`)
Minimal demo game. Replace with Jericho / TextWorld by
implementing the same `reset() / step() / valid_actions()` interface.

---

## Extending to Real Games

```python
# Drop-in replacement for TreasureHuntEnv
import jericho

class JerichoEnv:
    def __init__(self, rom_path):
        self.env = jericho.FrotzEnv(rom_path)

    def reset(self):
        obs, _ = self.env.reset()
        return obs

    def valid_actions(self):
        return self.env.get_valid_actions()

    def step(self, action_str):
        obs, reward, done, _ = self.env.step(action_str)
        return obs, reward, done
```

---

## Paper Reference

> Wang, H., Zhao, M., Sun, J., & Liu, W. (2025).
> *Design and Optimization of Reinforcement Learning-Based Agents in Text-Based Games.*
> International Journal of Computer Science and Information Technology, 5(2).
> DOI: 10.62051/ijcsit.v5n2.02
