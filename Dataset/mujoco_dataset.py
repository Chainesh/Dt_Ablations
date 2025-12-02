import gymnasium as gym
import numpy as np
import pickle
import os
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

def collect_trajectories(env_name, policy, num_trajectories, policy_label):
    env = gym.make(env_name)
    trajectories = []
    
    print(f"\nCollecting {num_trajectories} trajectories with {policy_label} policy...")
    
    for i in range(num_trajectories):
        obs, _ = env.reset()
        done = False
        truncated = False
        
        observations = []
        actions = []
        rewards = []
        
        while not (done or truncated):
            if policy == "random":
                action = env.action_space.sample()
            else:
                action, _ = policy.predict(obs, deterministic=False)
            
            observations.append(obs)
            actions.append(action)
            
            obs, reward, done, truncated, _ = env.step(action)
            rewards.append([reward])
        
        trajectory = {
            'observations': np.array(observations, dtype=np.float32),
            'actions': np.array(actions, dtype=np.float32),
            'raw_rewards': np.array(rewards, dtype=np.float32)
        }
        trajectories.append(trajectory)
        
        if (i + 1) % 100 == 0:
            print(f"  Collected {i + 1}/{num_trajectories} trajectories")
    
    env.close()
    return trajectories

def train_until_threshold(env_name, threshold, policy_label, max_timesteps=5000000, eval_freq=50000):
    print(f"\nTraining {policy_label} policy until return >= {threshold}...")
    env = gym.make(env_name)
    
    model = PPO("MlpPolicy", env, verbose=0)
    total_steps = 0
    
    while total_steps < max_timesteps:
        model.learn(total_timesteps=eval_freq, reset_num_timesteps=False)
        total_steps += eval_freq
        
        mean_return, std_return = evaluate_policy(model, env, n_eval_episodes=50, deterministic=True)
        print(f"  Steps: {total_steps}, Mean return (50 eps): {mean_return:.2f} ± {std_return:.2f}")
        
        if mean_return >= threshold:
            print(f"  Reached threshold! Final return: {mean_return:.2f}")
            break
    
    env.close()
    return model

def create_dataset(env_name, medium_threshold, expert_threshold, output_dir="datasets"):
    os.makedirs(output_dir, exist_ok=True)
    
    all_trajectories = []
    
    print(f"Creating dataset for {env_name}")
    print("="*60)
    
    random_trajs = collect_trajectories(env_name, "random", 3000, "medium-replay")
    all_trajectories.extend(random_trajs)
    
    medium_policy = train_until_threshold(env_name, medium_threshold, "medium")
    medium_trajs = collect_trajectories(env_name, medium_policy, 2000, "medium")
    all_trajectories.extend(medium_trajs)
    
    expert_policy = train_until_threshold(env_name, expert_threshold, "expert")
    expert_trajs = collect_trajectories(env_name, expert_policy, 2000, "expert")
    all_trajectories.extend(expert_trajs)
    
    env_short_name = env_name.split('-')[0].lower()
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    filename = f"{env_short_name}_dt_{timestamp}.pkl"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'wb') as f:
        pickle.dump(all_trajectories, f)
    
    medium_policy_filename = f"{env_short_name}_medium_policy_{timestamp}.zip"
    medium_policy_filepath = os.path.join(output_dir, medium_policy_filename)
    medium_policy.save(medium_policy_filepath)
    
    expert_policy_filename = f"{env_short_name}_expert_policy_{timestamp}.zip"
    expert_policy_filepath = os.path.join(output_dir, expert_policy_filename)
    expert_policy.save(expert_policy_filepath)
    
    print(f"\n{'='*60}")
    print(f"Dataset saved to: {filepath}")
    print(f"Medium policy saved to: {medium_policy_filepath}")
    print(f"Expert policy saved to: {expert_policy_filepath}")
    print(f"Total trajectories: {len(all_trajectories)}")
    print(f"  Random (medium-replay): 3000")
    print(f"  Medium: 2000")
    print(f"  Expert: 2000")
    print(f"{'='*60}\n")
    
    return filepath, medium_policy_filepath, expert_policy_filepath

if __name__ == "__main__":
    env_configs = {
        "HalfCheetah-v5": {"medium": 2000, "expert": 3700},
        "Hopper-v5": {"medium": 2000, "expert": 3000},
    }
    
    for env_name, thresholds in env_configs.items():
        create_dataset(env_name, thresholds["medium"], thresholds["expert"])