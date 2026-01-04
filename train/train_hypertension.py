import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import DQN
from environments.hypertension_env import HypertensionEnv

def train_hypertension():
    env = HypertensionEnv()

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

    model.learn(total_timesteps=10000)

    os.makedirs("models", exist_ok=True)
    model.save("models/hypertension_dqn")

    print("✅ Hypertension model trained and saved successfully")

if __name__ == "__main__":
    train_hypertension()
