import gymnasium as gym
from gymnasium import spaces
import numpy as np

class AsthmaEnv(gym.Env):
    """
    Simulated environment for Asthma Treatment Recommendation
    """

    def __init__(self):
        super(AsthmaEnv, self).__init__()

        # Actions: 0=decrease medication, 1=no change, 2=increase medication
        self.action_space = spaces.Discrete(3)

        # State: [symptom severity (0-10), peak flow (100-600), age]
        self.observation_space = spaces.Box(
            low=np.array([0, 100, 5], dtype=np.float32),
            high=np.array([10, 600, 90], dtype=np.float32)
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.severity = np.random.uniform(4, 8)
        self.peak_flow = np.random.uniform(200, 450)
        self.age = np.random.randint(10, 70)
        self.steps = 0

        state = np.array(
            [self.severity, self.peak_flow, self.age],
            dtype=np.float32
        )
        return state, {}

    def step(self, action):
        # Treatment effect
        if action == 0:  # decrease medication
            self.severity += np.random.uniform(0.5, 1.2)
            self.peak_flow -= np.random.uniform(10, 30)
        elif action == 2:  # increase medication
            self.severity -= np.random.uniform(0.5, 1.2)
            self.peak_flow += np.random.uniform(10, 30)

        # Natural fluctuation
        self.severity += np.random.uniform(-0.3, 0.3)
        self.peak_flow += np.random.uniform(-10, 10)

        # Keep values in range
        self.severity = np.clip(self.severity, 0, 10)
        self.peak_flow = np.clip(self.peak_flow, 100, 600)

        # Reward logic
        if self.severity <= 3 and self.peak_flow >= 450:
            reward = 10
        elif self.severity <= 5:
            reward = 5
        else:
            reward = -10

        self.steps += 1

        terminated = self.severity >= 10 or self.peak_flow <= 100
        truncated = self.steps >= 30

        state = np.array(
            [self.severity, self.peak_flow, self.age],
            dtype=np.float32
        )
        return state, reward, terminated, truncated, {}

# test case
if __name__ == "__main__":
    env = AsthmaEnv()
    state, _ = env.reset()
    print("Initial state:", state)

    for step in range(5):
        action = env.action_space.sample()  # random action
        state, reward, done, truncated, _ = env.step(action)
        print(
            f"Step {step + 1} | "
            f"State: {state} | "
            f"Reward: {reward}"
        )

        if done or truncated:
            print("Episode ended")
            break
