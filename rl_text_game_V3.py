import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# --------------------------------------------------
# 1. ENVIRONMENT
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
# 2. VOCABULARY
# --------------------------------------------------
class Vocabulary:
    def __init__(self):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}

    def build(self, texts):
        idx = 2
        for text in texts:
            for word in text.lower().split():
                word = word.strip(".,")
                if word not in self.word2idx:
                    self.word2idx[word] = idx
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
# 3. DQN NETWORK
# --------------------------------------------------
class DQN(nn.Module):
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
        q_values = self.fc(hidden[-1])
        return q_values


# --------------------------------------------------
# 4. DQN AGENT
# --------------------------------------------------
class DQNAgent:
    def __init__(self, vocab_size, num_actions):
        self.num_actions = num_actions
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.batch_size = 32

        self.memory = deque(maxlen=1000)

        self.model = DQN(vocab_size, num_actions=num_actions)
        self.target_model = DQN(vocab_size, num_actions=num_actions)

        self.target_model.load_state_dict(self.model.state_dict())

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.loss_fn = nn.MSELoss()

    def select_action(self, state_tensor):
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)

        with torch.no_grad():
            q_values = self.model(state_tensor.unsqueeze(0))
            return torch.argmax(q_values).item()

    def store(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        for state, action, reward, next_state, done in batch:
            state = state.unsqueeze(0)
            next_state = next_state.unsqueeze(0)

            current_q = self.model(state)[0][action]

            with torch.no_grad():
                if done:
                    target_q = torch.tensor(reward)
                else:
                    next_q = torch.max(self.target_model(next_state))
                    target_q = reward + self.gamma * next_q

            loss = self.loss_fn(current_q, target_q)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def update_target(self):
        self.target_model.load_state_dict(self.model.state_dict())


# --------------------------------------------------
# 5. TRAINING
# --------------------------------------------------
env = TextGameEnv()

all_text = list(env.states.values()) + env.actions

vocab = Vocabulary()
vocab.build(all_text)

agent = DQNAgent(
    vocab_size=len(vocab.word2idx),
    num_actions=len(env.actions)
)

episodes = 500

for episode in range(episodes):
    state = vocab.encode(env.reset())

    total_reward = 0
    done = False
    step_count = 0

    while not done and step_count < 20:
        action = agent.select_action(state)

        next_text, reward, done = env.step(action)
        next_state = vocab.encode(next_text)

        agent.store(state, action, reward, next_state, done)
        agent.train_step()

        state = next_state
        total_reward += reward
        step_count += 1

    if episode % 20 == 0:
        agent.update_target()

    if episode % 50 == 0:
        print(
            f"Episode {episode} | Reward: {total_reward:.2f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )


# --------------------------------------------------
# 6. TESTING
# --------------------------------------------------
print("\nTesting trained DQN agent...\n")

state = vocab.encode(env.reset())
done = False
step_count = 0

while not done and step_count < 10:
    with torch.no_grad():
        q_values = agent.model(state.unsqueeze(0))

    action = torch.argmax(q_values).item()

    print("STATE:", env.states[env.state])
    print("Q-values:", q_values.numpy())
    print("ACTION:", env.actions[action])

    next_text, reward, done = env.step(action)

    print("REWARD:", reward)
    print("------------------------")

    state = vocab.encode(next_text)
    step_count += 1

print("Final State:", next_text)