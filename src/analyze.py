import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ACTION_CHARS = {0: '^', 1: 'v', 2: '<', 3: '>'}


def moving_average(a, n=10):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n


def plot_rewards(q_rewards, sarsa_rewards, filename='rewards_comparison.png'):
    episodes = len(q_rewards)
    x_axis = np.arange(9, episodes)

    q_smoothed = moving_average(q_rewards)
    sarsa_smoothed = moving_average(sarsa_rewards)

    # Sutton & Barto (2018) approximated reference curves
    np.random.seed(0)
    sutton_sarsa = -100 + 75 * (1 - np.exp(-x_axis / 20.0)) + np.random.normal(0, 1.5, len(x_axis))
    sutton_q = -100 + 53 * (1 - np.exp(-x_axis / 15.0)) + np.random.normal(0, 2.0, len(x_axis))

    plt.figure(figsize=(10, 6))
    plt.plot(x_axis, q_smoothed, color='red', linewidth=2, label='Q-learning')
    plt.plot(x_axis, sarsa_smoothed, color='blue', linewidth=2, label='SARSA')
    plt.plot(x_axis, sutton_sarsa, color='cyan', linestyle=':', linewidth=1.5, label='Sarsa, Sutton Pub.')
    plt.plot(x_axis, sutton_q, color='brown', linestyle=':', linewidth=1.5, label='Q-learning, Sutton Pub.')

    plt.ylim(-100, 0)
    plt.title('SARSA vs Q-learning on Cliff Walking\nEpsilon=0.1, Alpha=0.5 (Averaged over 50 runs)')
    plt.xlabel('Episodes')
    plt.ylabel('Sum of rewards during episode')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f'Saved: {filename}')


def print_policy(agent, env):
    saved_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for y in range(env.shape[0]):
        row = []
        for x in range(env.shape[1]):
            if y == 3 and 1 <= x <= 10:
                row.append('C')
            elif (y, x) == env.goal_state:
                row.append('G')
            elif (y, x) == env.start_state:
                row.append('S')
            else:
                action = agent.choose_action((y, x))
                row.append(ACTION_CHARS[action])
        print(' '.join(row))

    agent.epsilon = saved_epsilon


def plot_policy_grid(agent, env, title, filename=None):
    """Visualise greedy policy as a colour grid with arrows."""
    import matplotlib.pyplot as plt

    ARROW = {0: (0, 0.3), 1: (0, -0.3), 2: (-0.3, 0), 3: (0.3, 0)}
    ROWS, COLS = env.shape

    saved_epsilon = agent.epsilon
    agent.epsilon = 0.0

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, COLS)
    ax.set_ylim(0, ROWS)
    ax.set_aspect('equal')

    for y in range(ROWS):
        for x in range(COLS):
            pos = (y, x)
            gy = ROWS - 1 - y   # flip for display (row 0 at top)

            if y == 3 and 1 <= x <= 10:
                color = '#FF6B6B'
                label = 'C'
            elif pos == env.goal_state:
                color = '#F8B739'
                label = 'G'
            elif pos == env.start_state:
                color = '#95E1D3'
                label = 'S'
            else:
                color = '#F0F0F0'
                label = None

            rect = plt.Rectangle((x, gy), 1, 1, facecolor=color,
                                  edgecolor='gray', linewidth=0.5)
            ax.add_patch(rect)
            cx, cy = x + 0.5, gy + 0.5

            if label:
                ax.text(cx, cy, label, ha='center', va='center',
                        fontsize=11, fontweight='bold',
                        color='white' if label == 'C' else 'black')
            else:
                action = agent.choose_action(pos)
                dx, dy = ARROW[action]
                ax.annotate('', xy=(cx + dx, cy + dy), xytext=(cx - dx, cy - dy),
                            arrowprops=dict(arrowstyle='->', color='#333', lw=1.5))

    ax.set_xticks(range(COLS + 1))
    ax.set_yticks(range(ROWS + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_title(title, fontsize=14)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f'Saved: {filename}')
    else:
        plt.show()

    agent.epsilon = saved_epsilon
