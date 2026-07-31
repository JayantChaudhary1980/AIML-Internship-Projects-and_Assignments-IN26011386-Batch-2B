"""
CartPole-v1 Reinforcement Learning
Stable Baselines3 PPO
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

os.makedirs("models", exist_ok=True)
os.makedirs("output", exist_ok=True)

# Make vectorized environment
env = make_vec_env("CartPole-v1", n_envs=4)

print("Training PPO agent on CartPole-v1...")
model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./output/logs")
model.learn(total_timesteps=100_000)

model.save("models/cartpole_ppo")
print("Model saved to models/cartpole_ppo.zip")

# Evaluate
eval_env = make_vec_env("CartPole-v1", n_envs=1)
mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=20)
print(f"\nMean reward: {mean_reward:.2f} +/- {std_reward:.2f}")

# Test loaded model
print("\nLoading saved model and testing...")
loaded_model = PPO.load("models/cartpole_ppo")

rewards = []
import gymnasium as gym
test_env = gym.make("CartPole-v1")
for ep in range(10):
    obs, _ = test_env.reset()
    total = 0
    done = False
    while not done:
        action, _ = loaded_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = test_env.step(action)
        total += reward
        done = terminated or truncated
    rewards.append(total)
    print(f"  Episode {ep+1}: reward = {total}")

print(f"\nAverage reward over 10 episodes: {np.mean(rewards):.2f}")

# Plot rewards
plt.figure(figsize=(8, 4))
plt.plot(rewards, marker="o", color="#4f46e5")
plt.axhline(np.mean(rewards), color="red", linestyle="--", label=f"Mean: {np.mean(rewards):.1f}")
plt.title("CartPole-v1 PPO — Episode Rewards")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.tight_layout()
plt.savefig("output/rewards.png", dpi=150)
plt.close()
print("Reward plot saved to output/rewards.png")
