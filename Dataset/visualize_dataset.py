import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_analyze_dataset(filepath):
    with open(filepath, 'rb') as f:
        trajectories = pickle.load(f)
    
    print(f"Loaded {len(trajectories)} trajectories from {filepath}")
    
    medium_replay_trajs = trajectories[:2000]
    medium_trajs = trajectories[2000:4000]
    expert_trajs = trajectories[4000:6000]
    
    def get_returns(trajs):
        returns = []
        for traj in trajs:
            returns.append(traj['raw_rewards'].sum())
        return np.array(returns)
    
    medium_replay_returns = get_returns(medium_replay_trajs)
    medium_returns = get_returns(medium_trajs)
    expert_returns = get_returns(expert_trajs)
    
    def get_lengths(trajs):
        return np.array([len(traj['observations']) for traj in trajs])
    
    medium_replay_lengths = get_lengths(medium_replay_trajs)
    medium_lengths = get_lengths(medium_trajs)
    expert_lengths = get_lengths(expert_trajs)
    
    return {
        'medium_replay': {'returns': medium_replay_returns, 'lengths': medium_replay_lengths},
        'medium': {'returns': medium_returns, 'lengths': medium_lengths},
        'expert': {'returns': expert_returns, 'lengths': expert_lengths}
    }

def visualize_dataset(filepath):
    data = load_and_analyze_dataset(filepath)
    
    env_name = filepath.split('/')[-1].split('_')[0]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Dataset Analysis: {env_name}', fontsize=16, fontweight='bold')
    
    colors = {'medium_replay': '#FF6B6B', 'medium': '#4ECDC4', 'expert': "#50DB7A"}
    labels = {'medium_replay': 'Medium-Replay (Random)', 'medium': 'Medium', 'expert': 'Expert'}
    
    ax = axes[0, 0]
    for policy in ['medium_replay', 'medium', 'expert']:
        returns = data[policy]['returns']
        ax.hist(returns, bins=30, alpha=0.6, label=labels[policy], color=colors[policy])
    ax.set_xlabel('Episode Return')
    ax.set_ylabel('Frequency')
    ax.set_title('Return Distribution by Policy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    positions = [1, 2, 3]
    for i, policy in enumerate(['medium_replay', 'medium', 'expert']):
        returns = data[policy]['returns']
        parts = ax.violinplot([returns], positions=[positions[i]], widths=0.7,
                              showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_facecolor(colors[policy])
            pc.set_alpha(0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(['Medium-Replay', 'Medium', 'Expert'])
    ax.set_ylabel('Episode Return')
    ax.set_title('Return Distribution (Violin Plot)')
    ax.grid(True, alpha=0.3, axis='y')
    
    ax = axes[1, 0]
    for policy in ['medium_replay', 'medium', 'expert']:
        lengths = data[policy]['lengths']
        ax.hist(lengths, bins=30, alpha=0.6, label=labels[policy], color=colors[policy])
    ax.set_xlabel('Episode Length')
    ax.set_ylabel('Frequency')
    ax.set_title('Episode Length Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    stats_text = []
    for policy in ['medium_replay', 'medium', 'expert']:
        returns = data[policy]['returns']
        lengths = data[policy]['lengths']
        stats_text.append(f"{labels[policy]}:")
        stats_text.append(f"  Return: {returns.mean():.2f} ± {returns.std():.2f}")
        stats_text.append(f"  Min: {returns.min():.2f}, Max: {returns.max():.2f}")
        stats_text.append(f"  Length: {lengths.mean():.1f} ± {lengths.std():.1f}")
        stats_text.append("")
    
    ax.axis('off')
    ax.text(0.1, 0.9, '\n'.join(stats_text), transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    output_filename = filepath.replace('.pkl', '_visualization.png')
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_filename}")
    plt.show()

def print_detailed_stats(filepath):
    data = load_and_analyze_dataset(filepath)
    
    print("\n" + "="*60)
    print("DETAILED STATISTICS")
    print("="*60)
    
    for policy in ['medium_replay', 'medium', 'expert']:
        returns = data[policy]['returns']
        lengths = data[policy]['lengths']
        
        policy_name = {'medium_replay': 'Medium-Replay (Random)', 
                      'medium': 'Medium', 
                      'expert': 'Expert'}[policy]
        
        print(f"\n{policy_name}:")
        print(f"  Returns:")
        print(f"    Mean:   {returns.mean():.2f}")
        print(f"    Std:    {returns.std():.2f}")
        print(f"    Min:    {returns.min():.2f}")
        print(f"    Max:    {returns.max():.2f}")
        print(f"    Median: {np.median(returns):.2f}")
        print(f"  Episode Lengths:")
        print(f"    Mean:   {lengths.mean():.1f}")
        print(f"    Std:    {lengths.std():.1f}")
        print(f"    Min:    {lengths.min()}")
        print(f"    Max:    {lengths.max()}")

if __name__ == "__main__":
    dataset_path = "datasets/swimmer_dt_251201_211830.pkl"
    
    print_detailed_stats(dataset_path)
    visualize_dataset(dataset_path)