import sys
import os

# Allow imports from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import DQN
from environments.asthma_env import AsthmaEnv


def train_asthma():
    # Create Asthma environment
    env = AsthmaEnv()

    # Initialize DQN model
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=0.001,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=32,
        gamma=0.99,
        verbose=1
    )

    # Train the agent
    model.learn(total_timesteps=10000)

    # Save the trained model
    os.makedirs("models", exist_ok=True)
    model.save("models/asthma_dqn")

    print("✅ Asthma model trained and saved successfully")


if __name__ == "__main__":
    train_asthma()
