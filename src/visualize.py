import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation

ARROW_DELTAS = {0: (0, 0.27), 1: (0, -0.27), 2: (-0.27, 0), 3: (0.27, 0)}
CLIFF_COLOR  = '#922B21'
GOAL_COLOR   = '#D4AC0D'
START_COLOR  = '#1E8449'
TRAIL_COLOR  = '#1A5276'
EMPTY_COLOR  = '#2C3E50'
AGENT_COLOR  = '#3498DB'
ARROW_COLOR  = '#A9CCE3'


def _run_greedy(agent, env, max_steps=150):
    saved = agent.epsilon
    agent.epsilon = 0.0
    trajectory = []
    state = env.reset()
    trajectory.append(env.current_state)
    done = False
    for _ in range(max_steps):
        action = agent.choose_action(state)
        state, _, done = env.step(action)
        trajectory.append(env.current_state)
        if done:
            break
    agent.epsilon = saved
    return trajectory


def create_policy_gif(agent, env, filename, title='Greedy Policy'):
    trajectory = _run_greedy(agent, env)
    n_steps = len(trajectory) - 1
    trajectory = trajectory + [trajectory[-1]] * 6   # pause at end

    ROWS, COLS = env.shape
    fig, ax = plt.subplots(figsize=(13, 4))
    fig.patch.set_facecolor('#17202A')

    def draw(frame_idx):
        ax.clear()
        ax.set_facecolor('#17202A')
        ax.set_xlim(0, COLS)
        ax.set_ylim(0, ROWS)
        ax.set_aspect('equal')
        step_label = min(frame_idx, n_steps)
        ax.set_title(f'{title}   step {step_label} / {n_steps}',
                     fontsize=12, color='white', pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

        visited = set(trajectory[:frame_idx + 1])

        for r in range(ROWS):
            for c in range(COLS):
                pos = (r, c)
                is_cliff = (r == 3 and 1 <= c <= 10)
                is_goal  = (pos == env.goal_state)
                is_start = (pos == env.start_state)
                gy = ROWS - 1 - r         # flip: row 0 displayed at top
                cx, cy = c + 0.5, gy + 0.5

                if is_cliff:
                    fc = CLIFF_COLOR
                elif is_goal:
                    fc = GOAL_COLOR
                elif is_start:
                    fc = START_COLOR
                elif pos in visited:
                    fc = TRAIL_COLOR
                else:
                    fc = EMPTY_COLOR

                cell = patches.FancyBboxPatch(
                    (c + 0.04, gy + 0.04), 0.92, 0.92,
                    boxstyle='round,pad=0.02',
                    facecolor=fc, edgecolor='#626567', linewidth=0.5)
                ax.add_patch(cell)

                if is_cliff:
                    ax.text(cx, cy, 'C', ha='center', va='center',
                            fontsize=8, color='#FADBD8', fontweight='bold')
                elif is_goal:
                    ax.text(cx, cy, 'G', ha='center', va='center',
                            fontsize=11, color='white', fontweight='bold')
                elif is_start:
                    ax.text(cx, cy, 'S', ha='center', va='center',
                            fontsize=11, color='white', fontweight='bold')

                # policy arrow on every non-cliff non-goal cell
                if not is_cliff and not is_goal:
                    action = agent.choose_action(pos)
                    dx, dy = ARROW_DELTAS[action]
                    ax.annotate('', xy=(cx + dx, cy + dy),
                                xytext=(cx - dx, cy - dy),
                                arrowprops=dict(arrowstyle='->',
                                                color=ARROW_COLOR,
                                                lw=1.1,
                                                mutation_scale=12))

        # agent circle
        ar, ac = trajectory[frame_idx]
        agy = ROWS - 1 - ar
        circle = patches.Circle((ac + 0.5, agy + 0.5), 0.28,
                                 color=AGENT_COLOR, zorder=6)
        ax.add_patch(circle)
        plt.tight_layout()

    anim = FuncAnimation(fig, draw, frames=len(trajectory),
                         interval=250, repeat=True)
    anim.save(filename, writer='pillow', fps=4, dpi=90)
    plt.close()
    print(f'Saved: {filename}')
