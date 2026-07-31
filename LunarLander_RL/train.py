"""
LunarLander-v2 Reinforcement Learning
Stable Baselines3 PPO
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback

os.makedirs("models", exist_ok=True)
os.makedirs("output", exist_ok=True)

env     = make_vec_env("LunarLander-v2", n_envs=4)
eval_env = make_vec_env("LunarLander-v2", n_envs=1)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="models/",
    log_path="output/logs/",
    eval_freq=10_000,
    n_eval_episodes=10,
    deterministic=True,
    verbose=1,
)

print("Training PPO agent on LunarLander-v2...")
model = PPO(
    "MlpPolicy", env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=64,
    n_epochs=10,
    gamma=0.999,
    gae_lambda=0.98,
    ent_coef=0.01,
)
model.learn(total_timesteps=200_000, callback=eval_callback)

model.save("models/lunarlander_ppo")
print("Model saved to models/lunarlander_ppo.zip")

# Evaluate
mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=20)
print(f"\nMean reward: {mean_reward:.2f} +/- {std_reward:.2f}")

# Test loaded model
print("\nLoading and testing saved model...")
loaded_model = PPO.load("models/lunarlander_ppo")

import gymnasium as gym
rewards = []
test_env = gym.make("LunarLander-v2")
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
    print(f"  Episode {ep+1}: reward = {total:.1f}")

print(f"\nAverage reward over 10 episodes: {np.mean(rewards):.2f}")

# Plot
plt.figure(figsize=(8, 4))
plt.plot(rewards, marker="o", color="#4f46e5")
plt.axhline(np.mean(rewards), color="red", linestyle="--", label=f"Mean: {np.mean(rewards):.1f}")
plt.axhline(200, color="green", linestyle=":", label="Success threshold (200)")
plt.title("LunarLander-v2 PPO — Episode Rewards")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.tight_layout()
plt.savefig("output/rewards.png", dpi=150)
plt.close()
print("Reward plot saved to output/rewards.png")
