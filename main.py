import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from cliff_walking import CliffWalkingEnv
from train import run_experiment
from analyze import plot_rewards, print_policy
from visualize import create_policy_gif

os.makedirs('report', exist_ok=True)

if __name__ == '__main__':
    print('Running experiment (50 runs × 500 episodes)...')
    q_rewards, sarsa_rewards, q_agent, sarsa_agent = run_experiment(
        runs=50, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1
    )

    print(f'\nFinal 100-ep avg  |  Q-learning: {np.mean(q_rewards[-100:]):.1f}'
          f'  |  SARSA: {np.mean(sarsa_rewards[-100:]):.1f}')

    print('\nSaving reward comparison plot...')
    plot_rewards(q_rewards, sarsa_rewards, filename='report/rewards_comparison.png')

    env = CliffWalkingEnv()

    print('\nGenerating policy GIFs...')
    create_policy_gif(q_agent, env, 'report/ql_policy.gif',
                      title='Q-learning Greedy Policy')
    create_policy_gif(sarsa_agent, env, 'report/sarsa_policy.gif',
                      title='SARSA Greedy Policy')

    print('\nQ-learning Greedy Policy:')
    print_policy(q_agent, env)
    print('\nSARSA Greedy Policy:')
    print_policy(sarsa_agent, env)
    print('\nDone! All outputs saved to report/')
