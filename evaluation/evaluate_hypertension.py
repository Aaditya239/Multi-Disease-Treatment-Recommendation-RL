import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from environments.hypertension_env import HypertensionEnv

def evaluate_hypertension():
    env = HypertensionEnv()
    model = DQN.load("models/hypertension_dqn")

    rewards = []

    for episode in range(50):
        state, _ = env.reset()
        total_reward = 0

        for _ in range(30):
            action, _ = model.predict(state, deterministic=True)
            state, reward, done, truncated, _ = env.step(action)
            total_reward += reward

            if done or truncated:
                break

        rewards.append(total_reward)

    # Plot rewards
    os.makedirs("plots", exist_ok=True)
    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Hypertension Treatment RL Performance")
    plt.savefig("plots/hypertension_rewards.png")
    plt.show()

    print("✅ Hypertension evaluation completed and plot saved")

if __name__ == "__main__":
    evaluate_hypertension()
