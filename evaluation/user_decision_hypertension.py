import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import DQN
from environments.hypertension_env import HypertensionEnv

def get_recommendation():
    print("\n--- Hypertension Treatment Recommendation ---")

    systolic = float(input("Enter systolic BP: "))
    diastolic = float(input("Enter diastolic BP: "))
    age = int(input("Enter age: "))

    # Create state (same format as environment)
    state = np.array([systolic, diastolic, age], dtype=np.float32)

    # Load trained model
    model = DQN.load("models/hypertension_dqn")

    # Predict action
    action, _ = model.predict(state, deterministic=True)

    # Map action to advice
    if action == 0:
        decision = "Decrease medication"
    elif action == 1:
        decision = "No change in medication"
    else:
        decision = "Increase medication"

    print("\n🔍 Recommended Action:")
    print("➡️", decision)

    print("\n⚠️ Note: This is a simulated academic model, not medical advice.")

if __name__ == "__main__":
    get_recommendation()

