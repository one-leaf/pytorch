import os, time
import numpy as np
import torch

from model import PolicyNet
from agent import Agent, ACTIONS

GAME_ACTIONS_NUM = len(ACTIONS)
GAME_WIDTH, GAME_HEIGHT = 10, 20

ACTION_NAMES = {0: 'ROTATE', 1: 'LEFT', 2: 'RIGHT', 3: 'NONE', 4: 'DOWN'}


def print_hnext(state, h_next, threshold=0.0):
    """并排打印当前局面和二值化后的 h_next，观察两者的空间关系
    state: [1,2,20,10]（0=固定方块, 1=当前下落方块）；h_next: [1,1,20,10]（tanh 后 [-1,1]）
    """
    st = state[0] if state.ndim == 4 else state
    h = h_next[0, 0].detach().cpu().numpy() if torch.is_tensor(h_next) else np.asarray(h_next)[0, 0]
    print(f"      state (P=falling #=fixed)          h_next (> {threshold:.2f} -> +)")
    for y in range(st.shape[1]):
        s_row = "".join("P" if st[1, y, x] else ("#" if st[0, y, x] else ".") for x in range(st.shape[2]))
        h_row = "".join("+" if h[y, x] > threshold else "." for x in range(h.shape[1]))
        print(f"{y:2d}   {s_row}      |   {h_row}")
    print(f"h_next stats: min={h.min():.3f} max={h.max():.3f} mean={h.mean():.3f} "
          f"positive={(h > threshold).sum()}/{h.size}")


def play_one_game():
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    mf = os.path.join(curr_dir, 'model', 'model.pth')
    policy_net = PolicyNet(GAME_WIDTH, GAME_HEIGHT, GAME_ACTIONS_NUM, model_file=mf)

    agent = Agent(isRandomNextPiece=True)
    h_prev = None  # 循环记忆，每局从空开始

    step = 0
    while not agent.terminal:
        state = np.array([agent.current_state()])
        state_tensor = torch.FloatTensor(state).to(policy_net.device)

        policy_net.net.eval()
        with torch.no_grad():
            log_probs, values, _, h_next = policy_net.net(state_tensor, h_prev)
        probs = np.exp(log_probs[0].cpu().numpy())
        v_val = values[0].cpu().numpy()  # [N_q] quantiles
        v_median = v_val[len(v_val)//2]

        availables = agent.availables
        probs_masked = probs * availables.astype(np.float32)
        s = probs_masked.sum()
        if s > 1e-10:
            probs_masked = probs_masked / s
        else:
            probs_masked = availables.astype(np.float32)
            probs_masked = probs_masked / probs_masked.sum()

        action = int(np.argmax(probs_masked))

        # 清屏：Windows 用 cls，其他系统用打印换行（避免 TERM 环境变量问题）
        if os.name == 'nt':
            os.system('cls')
        # else:
            # print('\n' * 50)  # 打印50个换行代替 clear
        print(f"=== Step {step} === Action: {ACTION_NAMES[action]} | Piece: {agent.fallpiece['shape']} (rot={agent.fallpiece['rotation']}, x={agent.fallpiece['x']}, y={agent.fallpiece['y']})")
        agent.print()
        print_hnext(state, h_next)
        h_prev = h_next
        print(f"Probs: {dict(zip(ACTION_NAMES.values(), [f'{p:.3f}' for p in probs]))}")
        print(f"Availables: {dict(zip(ACTION_NAMES.values(), [f'{int(a)}' for a in availables]))}")
        print(f"V(s) : {v_median:.3f} (quantiles: {v_val.round(3)})")

        landed, removed = agent.step(action)
        if landed:
            print(f"  >> LANDED  cleared={removed}  piececount={agent.piececount}")

        step += 1
        time.sleep(0.2)

    agent.print()
    print(f"\nGame Over! piececount={agent.piececount} removedlines={agent.removedlines} steps={agent.steps}")


if __name__ == '__main__':
    play_one_game()
