import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from cliff_walking import CliffWalkingEnv
from agents import QLearningAgent, SarsaAgent


def train_agent(agent, env, episodes):
    rewards_per_episode = np.zeros(episodes)
    for ep in range(episodes):
        state = env.reset()
        action = agent.choose_action(state)
        total_reward = 0
        done = False
        while not done:
            next_state, reward, done = env.step(action)
            next_action = agent.choose_action(next_state)
            if isinstance(agent, QLearningAgent):
                agent.update(state, action, reward, next_state, done)
            elif isinstance(agent, SarsaAgent):
                agent.update(state, action, reward, next_state, next_action, done)
            state = next_state
            action = next_action
            total_reward += reward
        rewards_per_episode[ep] = total_reward
    return rewards_per_episode


def run_experiment(runs=50, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1):
    env = CliffWalkingEnv()
    q_all = np.zeros((runs, episodes))
    sarsa_all = np.zeros((runs, episodes))
    q_agent_final = None
    sarsa_agent_final = None

    for r in range(runs):
        q_agent = QLearningAgent(env.action_space, env.shape,
                                 alpha=alpha, gamma=gamma, epsilon=epsilon)
        sarsa_agent = SarsaAgent(env.action_space, env.shape,
                                 alpha=alpha, gamma=gamma, epsilon=epsilon)
        q_all[r] = train_agent(q_agent, env, episodes)
        sarsa_all[r] = train_agent(sarsa_agent, env, episodes)
        if r == runs - 1:
            q_agent_final = q_agent
            sarsa_agent_final = sarsa_agent

    avg_q = np.mean(q_all, axis=0)
    avg_sarsa = np.mean(sarsa_all, axis=0)
    return avg_q, avg_sarsa, q_agent_final, sarsa_agent_final


if __name__ == '__main__':
    from analyze import plot_rewards, print_policy

    print('Running experiment (50 runs × 500 episodes)...')
    q_rewards, sarsa_rewards, q_agent, sarsa_agent = run_experiment(runs=50, episodes=500)

    print('Saving reward comparison plot...')
    os.makedirs('../report', exist_ok=True)
    plot_rewards(q_rewards, sarsa_rewards, filename='../report/rewards_comparison.png')

    env = CliffWalkingEnv()
    print('\nQ-learning Greedy Policy:')
    print_policy(q_agent, env)
    print('\nSARSA Greedy Policy:')
    print_policy(sarsa_agent, env)
    print('\nDone! Plots saved to report/')
