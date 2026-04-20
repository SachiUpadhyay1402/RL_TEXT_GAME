# Reinforcement Learning Agent for a Text-Based Game

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# --------------------------------------------------
# 1. SIMPLE TEXT-BASED GAME ENVIRONMENT
# --------------------------------------------------
class TextGameEnv:
    def __init__(self):
        self.states = {
            0: "You are in a dark room. There is a key on the table.",
            1: "You picked up the key. There is a locked door ahead.",
            2: "The door is unlocked. Treasure is inside."
        }

        self.actions = [
            "look around",
            "take key",
            "open door"
        ]

        self.reset()

    def reset(self):
        self.state = 0
        self.has_key = False
        return self.states[self.state]

    def step(self, action_idx):
        action = self.actions[action_idx]
        reward = -0.1
        done = False

        if self.state == 0:
            if action == "take key":
                self.has_key = True
                self.state = 1
                reward = 2.0
            elif action == "look around":
                reward = -0.5
            else:
                reward = -1.0

        elif self.state == 1:
            if action == "open door" and self.has_key:
                self.state = 2
                reward = 10.0
                done = True
            elif action == "look around":
                reward = -0.5
            else:
                reward = -1.0

        return self.states[self.state], reward, done


# --------------------------------------------------
# 2. TEXT ENCODER (WORLD MODEL REPRESENTATION)
# --------------------------------------------------
class Vocabulary:
    def __init__(self):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}

    def build(self, texts):
        idx = 2
        for text in texts:
            for word in text.lower().split():
                word = word.strip(".,")
                if word not in self.word2idx:
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word
                    idx += 1

    def encode(self, text, max_len=20):
        tokens = []
        for word in text.lower().split():
            word = word.strip(".,")
            tokens.append(self.word2idx.get(word, 1))

        tokens = tokens[:max_len]
        while len(tokens) < max_len:
            tokens.append(0)

        return torch.tensor(tokens, dtype=torch.long)


# --------------------------------------------------
# 3. POLICY NETWORK
# --------------------------------------------------
class PolicyNetwork(nn.Module):
    def __init__(self, vocab_size, embedding_dim=32, hidden_dim=64, num_actions=3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_actions)

    def forward(self, x):
        emb = self.embedding(x)
        _, (hidden, _) = self.lstm(emb)
        logits = self.fc(hidden[-1])
        return torch.softmax(logits, dim=-1)


# --------------------------------------------------
# 4. REINFORCE / POLICY GRADIENT AGENT
# --------------------------------------------------
class Agent:
    def __init__(self, policy_net, lr=0.001, gamma=0.99):
        self.policy_net = policy_net
        self.optimizer = optim.Adam(policy_net.parameters(), lr=lr)
        self.gamma = gamma

        self.log_probs = []
        self.rewards = []

    def select_action(self, state_tensor):
        probs = self.policy_net(state_tensor.unsqueeze(0))
        dist = Categorical(probs)
        action = dist.sample()

        self.log_probs.append(dist.log_prob(action))
        return action.item()

    def store_reward(self, reward):
        self.rewards.append(reward)

    def update(self):
        returns = []
        G = 0

        for reward in reversed(self.rewards):
            G = reward + self.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns)

        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        loss = []
        for log_prob, G in zip(self.log_probs, returns):
            entropy_bonus = 0.01
            loss.append(-log_prob * G - entropy_bonus * log_prob)

        loss = torch.stack(loss).sum()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.log_probs = []
        self.rewards = []


# --------------------------------------------------
# 5. TRAINING LOOP
# --------------------------------------------------
env = TextGameEnv()

all_text = list(env.states.values()) + env.actions
vocab = Vocabulary()
vocab.build(all_text)

policy_net = PolicyNetwork(vocab_size=len(vocab.word2idx))
agent = Agent(policy_net)

num_episodes = 500

for episode in range(num_episodes):
    state = env.reset()
    done = False
    total_reward = 0

    max_steps = 20
    step_count = 0

    while not done and step_count < max_steps:
        state_tensor = vocab.encode(state)

        action = agent.select_action(state_tensor)

        next_state, reward, done = env.step(action)

        agent.store_reward(reward)
        total_reward += reward
        state = next_state
        step_count += 1

    # Penalty if the agent gets stuck and never finishes
    if not done:
        agent.store_reward(-5.0)

    agent.update()

    if episode % 50 == 0:
        print(f"Episode {episode}: Reward = {total_reward:.2f}")


# --------------------------------------------------
# 6. TEST THE TRAINED AGENT
# --------------------------------------------------
print("Testing Agent...")
state = env.reset()
done = False
max_test_steps = 20
step_count = 0

while not done and step_count < max_test_steps:
    print("STATE:", state)

    state_tensor = vocab.encode(state)

    with torch.no_grad():
        probs = policy_net(state_tensor.unsqueeze(0))

    print("Probabilities:", probs.numpy())
    action = torch.argmax(probs).item()
    print("ACTION:", env.actions[action])

    state, reward, done = env.step(action)
    print("REWARD:", reward)
    print("----------------------")
    step_count += 1

if done:
    print("Final State:", state)
else:
    print("Agent got stuck during testing and never reached the goal.")