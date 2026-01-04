import sys
import os

# Allow imports from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from environments.asthma_env import AsthmaEnv


def evaluate_asthma():
    # Create environment
    env = AsthmaEnv()

    # Load trained model
    model = DQN.load("models/asthma_dqn")

    rewards = []

    # Run evaluation episodes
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

    # Plot results
    os.makedirs("plots", exist_ok=True)
    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Asthma Treatment RL Performance")
    plt.grid(True)
    plt.savefig("plots/asthma_rewards.png")
    plt.show()

    print("✅ Asthma evaluation completed and plot saved")


if __name__ == "__main__":
    evaluate_asthma()
