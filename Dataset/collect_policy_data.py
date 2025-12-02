import gymnasium as gym
import numpy as np
import pickle
from stable_baselines3 import PPO

def extract_trajectories_from_policy(policy_path, env_name, num_trajectories, output_path):
    policy = PPO.load(policy_path)
    env = gym.make(env_name)
    
    trajectories = []
    
    print(f"Extracting {num_trajectories} trajectories from {policy_path}...")
    
    for i in range(num_trajectories):
        obs, _ = env.reset()
        done = False
        truncated = False
        
        observations = []
        actions = []
        rewards = []
        
        while not (done or truncated):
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
            print(f"  Extracted {i + 1}/{num_trajectories} trajectories")
    
    env.close()
    
    with open(output_path, 'wb') as f:
        pickle.dump(trajectories, f)
    
    print(f"Saved {len(trajectories)} trajectories to {output_path}")
    
    returns = [traj['raw_rewards'].sum() for traj in trajectories]
    print(f"Average return: {np.mean(returns):.2f} ± {np.std(returns):.2f}")

if __name__ == "__main__":
    policy_path = "datasets/halfcheetah_expert_policy_241128_123456.zip"
    env_name = "HalfCheetah-v4"
    num_trajectories = 2000
    output_path = "datasets/additional_expert_trajectories.pkl"
    
    extract_trajectories_from_policy(policy_path, env_name, num_trajectories, output_path)