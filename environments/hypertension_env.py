import gymnasium as gym
from gymnasium import spaces
import numpy as np

class HypertensionEnv(gym.Env):
    """
    Simulated environment for Hypertension Treatment Recommendation
    """

    def __init__(self):
        super(HypertensionEnv, self).__init__()

        # Actions: 0=decrease medication, 1=no change, 2=increase medication
        self.action_space = spaces.Discrete(3)

        # State: [systolic BP, diastolic BP, age]
        self.observation_space = spaces.Box(
            low=np.array([80, 50, 18], dtype=np.float32),
            high=np.array([220, 140, 90], dtype=np.float32)
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.systolic = np.random.uniform(140, 180)
        self.diastolic = np.random.uniform(90, 120)
        self.age = np.random.randint(30, 80)
        self.steps = 0

        state = np.array(
            [self.systolic, self.diastolic, self.age],
            dtype=np.float32
        )
        return state, {}

    def step(self, action):
        # Treatment effect
        if action == 0:   # decrease medication
            self.systolic += np.random.uniform(3, 8)
            self.diastolic += np.random.uniform(2, 6)
        elif action == 2: # increase medication
            self.systolic -= np.random.uniform(3, 8)
            self.diastolic -= np.random.uniform(2, 6)

        # Natural fluctuation
        self.systolic += np.random.uniform(-2, 2)
        self.diastolic += np.random.uniform(-2, 2)

        # Reward logic
        if 90 <= self.systolic <= 120 and 60 <= self.diastolic <= 80:
            reward = 10
        elif 120 < self.systolic <= 140 or 80 < self.diastolic <= 90:
            reward = 5
        else:
            reward = -10

        self.steps += 1

        terminated = (
            self.systolic < 80 or self.systolic > 220 or
            self.diastolic < 50 or self.diastolic > 140
        )
        truncated = self.steps >= 30

        state = np.array(
            [self.systolic, self.diastolic, self.age],
            dtype=np.float32
        )
        return state, reward, terminated, truncated, {}

# for test
if __name__ == "__main__":
    env = HypertensionEnv()
    state, _ = env.reset()
    print("Initial state:", state)

    for _ in range(5):
        action = env.action_space.sample()
        state, reward, done, truncated, _ = env.step(action)
        print("State:", state, "Reward:", reward)
        if done or truncated:
            break
