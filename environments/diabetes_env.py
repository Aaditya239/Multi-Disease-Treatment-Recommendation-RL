import gymnasium as gym
from gymnasium import spaces
import numpy as np

class DiabetesEnv(gym.Env):
    """
    Simulated environment for Diabetes Treatment Recommendation
    """

    def __init__(self):
        super(DiabetesEnv, self).__init__()

        # Actions: 0=decrease dose, 1=no change, 2=increase dose
        self.action_space = spaces.Discrete(3)

        # State: [glucose level, BMI, age]
        self.observation_space = spaces.Box(
            low=np.array([50, 15, 18], dtype=np.float32),
            high=np.array([300, 40, 90], dtype=np.float32)
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.glucose = np.random.uniform(150, 250)
        self.bmi = np.random.uniform(18, 35)
        self.age = np.random.randint(25, 70)
        self.steps = 0

        state = np.array([self.glucose, self.bmi, self.age], dtype=np.float32)
        return state, {}

    def step(self, action):
        # Apply treatment effect
        if action == 0:  # decrease insulin
            self.glucose += np.random.uniform(5, 15)
        elif action == 2:  # increase insulin
            self.glucose -= np.random.uniform(5, 15)

        # Natural fluctuation
        self.glucose += np.random.uniform(-3, 3)

        # Reward logic
        if 80 <= self.glucose <= 130:
            reward = 10
        elif 70 <= self.glucose <= 180:
            reward = 5
        else:
            reward = -10

        self.steps += 1

        terminated = self.glucose < 50 or self.glucose > 300
        truncated = self.steps >= 30

        state = np.array([self.glucose, self.bmi, self.age], dtype=np.float32)
        return state, reward, terminated, truncated, {}

if __name__ == "__main__":
    env = DiabetesEnv()
    state, _ = env.reset()
    print("Initial state:", state)

    for _ in range(5):
        action = env.action_space.sample()
        state, reward, done, truncated, _ = env.step(action)
        print("State:", state, "Reward:", reward)

        if done or truncated:
            break
