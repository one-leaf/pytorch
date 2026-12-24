import os, glob, pickle, shutil

from model import PolicyNet, data_dir, data_wait_dir, model_file, model_dir, log_nan
from agent import ACTIONS

import time
from datetime import datetime
import os, math, copy

import numpy as np
import torch

from status import read_train_state, save_train_state, set_train_value, train_file
from transformer import AUX_THRESHOLDS

# 定义游戏的动作
GAME_ACTIONS_NUM = len(ACTIONS)
GAME_WIDTH, GAME_HEIGHT = 10, 20
H_SHAPE = (1, GAME_HEIGHT, GAME_WIDTH)  # 循环记忆形状 [1, 20, 10]


class PPODataset(torch.utils.data.Dataset):
    """PPO 数据集，每个 pkl 包含一局游戏的所有 step:
    (state, ref_prob, log_prob, action, h_in, r_step, is_terminal, availables, v_t)
    load_data 后扩展为 10 元素: (state, ref_prob, log_prob, action, h_in, gae_advantage, td_target, availables, landed, aux_label)
    aux_label: 消行间隔是否 <= AUX_THRESHOLDS 各阈值（ordinal 多阈值标签），旧数据无 removed 字段时为 -1（跳过监督）
    """
    def __init__(self, data_dir, max_files, min_new_files, n_train_times=3):
        self.data_dir = data_dir
        self.max_files = max_files
        self.min_new_files = min_new_files
        self.n_train_times = n_train_times
        self.file_list = []
        self.newsample = []
        self.data = {}
        self._flat_index = []
        self.move_wait_files()
        self.load_game_files()
        self.load_data()

    def __len__(self):
        return len(self._flat_index)

    def __getitem__(self, index):
        fn, step_idx = self._flat_index[index]
        state, ref_prob, log_prob, action, h_in, gae_advantage, td_target, availables, landed, aux_label = self.data[fn][step_idx]
        return (torch.from_numpy(state).float(),
                torch.from_numpy(ref_prob).float(),
                torch.from_numpy(log_prob).float(),
                torch.as_tensor(action).long(),
                torch.from_numpy(h_in).float(),
                torch.as_tensor(gae_advantage).float(),
                torch.as_tensor(td_target).float(),
                torch.from_numpy(availables).float(),
                torch.as_tensor(landed).float(),
                torch.from_numpy(aux_label).float())

    def move_wait_files(self):
        """将 wait 目录的 pkl 全部移入 data 目录（清空 wait，防止堆积）
        如果文件数不够，等待直到满足要求（wait + data 总数）"""
        while True:
            wait_files = sorted(glob.glob(os.path.join(data_wait_dir, "*.pkl")),
                                key=lambda x: os.path.getmtime(x))
            data_files = glob.glob(os.path.join(self.data_dir, "*.pkl"))
            total_files = len(wait_files) + len(data_files)
            time.sleep(1)

            if total_files >= self.min_new_files:
                break

            print(f"Insufficient data: wait={len(wait_files)}, data={len(data_files)}, total={total_files}, need {self.min_new_files}, waiting...")
            time.sleep(30)

        for fn in wait_files:
            dest = os.path.join(self.data_dir, os.path.basename(fn))
            if os.path.exists(dest):
                os.remove(dest)
            os.rename(fn, dest)
            self.newsample.append(dest)

        print(f"moved {len(wait_files)} files to train, newsample: {len(self.newsample)}")

    def load_game_files(self):
        """加载 data 目录的文件列表，按时间倒序，动态删除以保证每局被训练 n_train_times 次"""
        files = sorted(glob.glob(os.path.join(self.data_dir, "*.pkl")),
                       key=lambda x: os.path.getmtime(x), reverse=True)

        if not files:
            print("no data files found")
            return

        print(f"first time: {time.strftime('%y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(files[-1])))}")
        print(f"last time:  {time.strftime('%y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(files[0])))}")

        # 动态删除：每轮删除 newsample // n_train_times 个最旧文件
        # 数据池稳定在 (T-1)*P，每局存活恰好 T 轮
        n_new = len(self.newsample)
        to_delete_by_rotation = n_new // self.n_train_times if n_new >= self.n_train_times else 0
        keep_count = min(len(files), self.max_files)
        keep_count = max(0, keep_count - to_delete_by_rotation)

        for i, filename in enumerate(files):
            if i < keep_count and os.path.getsize(filename) > 0:
                self.file_list.append(filename)
            else:
                os.remove(filename)

        deleted = len(files) - len(self.file_list)
        print(f"loaded {len(self.file_list)} files, deleted {deleted} (pool rotation: {to_delete_by_rotation})")

    def load_data(self):
        """将所有 pkl 加载到内存，按 episode 预计算 GAE advantage"""
        start_time = time.time()
        gamma = 0.99
        lam = 0.99  # GAE lambda：0=TD(0)，1=MC，0.95 平衡偏差方差

        # ── 加载数据，按 episode 计算 GAE ──
        for c, fn in enumerate(self.file_list):
            try:
                with open(fn, "rb") as f:
                    steps = pickle.load(f)

                n_steps = len(steps)
                if n_steps == 0:
                    print(f"file {fn} is empty, skipping")
                    continue

                # ── 标准 PPO GAE（按落地边界折算）──
                # delta = R[t] + γ * v_t[t+1] - v_t[t]
                # gae = delta + γλ * gae_next * (1 - landed)  # 落地步截断，不向前一个方块传播
                # td_target = gae + v_t                        # 锚定在旧价值上，不会趋近0
                v_t = np.array([float(step["v_t"]) for step in steps])
                R = np.array([float(step["r_step"]) for step in steps])
                landed = np.array([float(step["landed"]) for step in steps])

                # 从后往前计算 GAE
                # 按照落地步截断，落地步的 GAE 限制到同一个方块内
                # td = R[t] + γ * v_t[t+1]
                # gae[t] = td - v_t[t] + γλ * gae[t+1] * (1 - landed[t])
                gae_advantages = np.zeros(n_steps)
                gae_next = 0.0
                for t in reversed(range(n_steps)):
                    v_next = v_t[t + 1] if t + 1 < n_steps else 0.0
                    delta = R[t] + gamma * v_next - v_t[t]
                    non_terminal = 1.0 - landed[t]  # 落地步截断
                    gae_advantages[t] = delta + gamma * lam * gae_next * non_terminal
                    gae_next = gae_advantages[t]

                # td_target = gae + v_t（标准 PPO）
                td_targets = gae_advantages + v_t
                td_targets = np.clip(td_targets, -1.0, 0.0)

                # ── 消行间隔标签（ordinal 多阈值）──
                # interval[t] = N(t) - L(t)：N 为 t 及之后首次消行步号，L 为 t 之前最近消行步号（无则 -1）
                # 无后续消行（删失）时各阈值均记 0；旧数据无 removed 字段时标签记 -1 跳过监督
                n_aux = len(AUX_THRESHOLDS)
                if all("removed" in s for s in steps):
                    cleared = [int(s["removed"] or 0) > 0 for s in steps]
                    next_clear = [-1] * n_steps
                    nxt = -1
                    for t in range(n_steps - 1, -1, -1):
                        if cleared[t]:
                            nxt = t
                        next_clear[t] = nxt
                    aux_labels = []
                    last_clear = -1
                    for t in range(n_steps):
                        N = next_clear[t]
                        if N < 0:
                            aux_labels.append(np.zeros(n_aux, dtype=np.float32))
                        else:
                            interval = N - last_clear
                            aux_labels.append(np.array(
                                [1.0 if interval <= th else 0.0 for th in AUX_THRESHOLDS],
                                dtype=np.float32))
                        if cleared[t]:
                            last_clear = t
                else:
                    aux_labels = [np.full(n_aux, -1.0, dtype=np.float32) for _ in range(n_steps)]

                # 扩展为 10 元素 tuple: (state, ref_prob, log_prob, action, h_in, gae_advantage, td_target, availables, landed, aux_label)
                steps_out = []
                for i, step in enumerate(steps):
                    h_in = step.get("h_in")
                    if h_in is None:
                        h_in = np.zeros(H_SHAPE, dtype=np.float32)
                    steps_out.append((step["state"], step["ref_prob"], step["log_prob"],
                                      step["action"], h_in,
                                      gae_advantages[i], td_targets[i], step["availables"], landed[i],
                                      aux_labels[i]))

                self.data[fn] = steps_out
                if c == 0:
                    max_probs = [max(step["ref_prob"]) for step in steps]
                    print(f"\n=== First file debug: {fn}, length: {n_steps} ===")
                    print(f"landed:    \n{[int(x) for x in landed]}")
                    print(f"R:         \n{[int(x) for x in R]}")
                    print(f"v_t:       \n{[round(float(v), 3) for v in v_t]}")
                    print(f"TD:        \n{[round(float(t), 3) for t in td_targets]}")
                    print(f"GAE:       \n{[round(float(a), 3) for a in gae_advantages]}")
                    print(f"Max probs: \n{[round(float(p), 3) for p in max_probs]}")
                    print("=" * 40)

            except Exception as e:
                print(f"file {fn} error: {e}")
                if os.path.exists(fn):
                    os.remove(fn)
                self.file_list.remove(fn)

        # 统计 GAE 的分布（保存到实例属性）
        gae_all = np.array([step[6] for steps in self.data.values() for step in steps])
        self.gae_mean = float(gae_all.mean()) if len(gae_all) > 0 else 0.0
        self.gae_std = float(gae_all.std()) if len(gae_all) > 0 else 0.0
        if len(gae_all) > 0:
            print(f"GAE raw: mean={self.gae_mean:.3f} std={self.gae_std:.3f} min={gae_all.min():.3f} max={gae_all.max():.3f}")

        # 辅助标签分布：各阈值正样本率（-1 为无效/旧数据）
        aux_all = np.array([step[9] for steps in self.data.values() for step in steps])
        if len(aux_all) > 0:
            valid = aux_all[:, 0] >= 0
            if valid.any():
                rates = aux_all[valid].mean(axis=0)
                print(f"aux(clear interval) labels: valid={int(valid.sum())}/{len(aux_all)}, "
                      f"pos_rate={[round(float(r), 3) for r in rates]}")
            else:
                print("aux(clear interval) labels: no valid labels (old data without removed)")

        self._flat_index = [(fn, i) for fn in self.file_list for i in range(len(self.data[fn]))]

        print(f"loaded {len(self._flat_index)} steps in {time.time() - start_time:.1f}s")



class PPOTrain():
    def __init__(self):
        self.batch_size = 512
        self.learn_rate = 1e-5
        self.lr_multiplier = 1.0
        self.max_files = 10000          # data 目录最大保留文件数（安全上限，需 ≥ 2 × P × n_train_times）
        self.n_train_times = 2          # 每局严格保证被训练的轮数
        self.min_new_files = self.max_files*0.9          # 至少有1个新文件就训练（不限制移动数量，清空 wait 目录）
        self.kl_targ = 0.02             # KL 超过 0.04 降速，低于 0.01 加速

        # PPO 超参数
        self.ppo_clip_eps = 0.2
        self.ppo_beta = 0.05             # KL 惩罚系数，beta*KL=0.05*0.4=0.02
        self.ppo_entropy_weight = 1     # 熵正则（初始值，会自适应调整）
        self.entropy_target = 1.0       # 目标 entropy（自适应控制目标）
        self.entropy_ema = 1.0          # entropy EMA（用于自适应控制）
        self.aux_clear_coef = 0.05      # 消行间隔辅助损失系数
        self.n_epochs = 1               # 每轮训练只跑 1 个 epoch，训练次数由 min_new_files 控制

    def policy_update(self, sample_data):
        """PPO 策略更新"""
        state_batch, _ref_probs_batch, log_probs_old_batch, actions_batch, h_batch, gae_advantage_batch, td_target_batch, availables_batch, _landed_batch, aux_label_batch = sample_data
        acc, kl, entropy, value_loss, aux_ce = self.policy_net.train_step_ppo(
            state_batch, log_probs_old_batch, actions_batch, h_batch,
            gae_advantage_batch, td_target_batch,
            self.learn_rate * self.lr_multiplier,
            clip_eps=self.ppo_clip_eps,
            beta=self.ppo_beta,
            entropy_weight=self.ppo_entropy_weight,
            availables_batch=availables_batch,
            aux_label_batch=aux_label_batch,
            aux_coef=self.aux_clear_coef
        )
        return acc, kl, entropy, value_loss, aux_ce

    def run(self):
        """启动 PPO 训练"""
        try:
            # 先创建/加载模型（确保 model_file 存在，selfplay 才能启动）
            try:
                self.policy_net = PolicyNet(
                    GAME_WIDTH, GAME_HEIGHT, GAME_ACTIONS_NUM, model_file=model_file, l2_const=1e-4
                )
            except Exception as e:
                import traceback
                traceback.print_exc()
                time.sleep(60)
                return

            # 等待 selfplay 产生训练数据（PPODataset 内部会等待文件数足够）
            print("start data loader")
            self.dataset = PPODataset(data_dir, self.max_files, self.min_new_files, self.n_train_times)
            print("end data loader")

            train_state = read_train_state()
            self.lr_multiplier = train_state["training"]["lr_multiplier"]
            self.ppo_entropy_weight = float(train_state["training"].get("entropy_weight", 1.0))
            self.entropy_ema = float(train_state["training"].get("entropy_ema", 1.0))
            print(f"batch_size: {self.batch_size}, lr_multiplier: {self.lr_multiplier}, entropy_weight: {self.ppo_entropy_weight}, entropy_ema: {self.entropy_ema}, learn_rate: {self.learn_rate * self.lr_multiplier}")

            # 训练循环（n_epochs 个 epoch，保证每局被训练 n_epochs 次）
            _sum_acc = _sum_kl = _sum_ent = _sum_vl = _sum_aux = 0.0
            _num_batches = 0
            for epoch in range(self.n_epochs):
                training_loader = torch.utils.data.DataLoader(
                    self.dataset, batch_size=self.batch_size, shuffle=True, num_workers=0
                )
                _epoch_acc = _epoch_kl = _epoch_ent = _epoch_vl = _epoch_aux = 0.0
                _epoch_batches = 0
                for i, data in enumerate(training_loader):
                    acc, kl, entropy, value_loss, aux_ce = self.policy_update(data)
                    _sum_acc += acc
                    _sum_kl += kl
                    _sum_ent += entropy
                    _sum_vl += value_loss
                    _sum_aux += aux_ce
                    _num_batches += 1
                    _epoch_acc += acc
                    _epoch_kl += kl
                    _epoch_ent += entropy
                    _epoch_vl += value_loss
                    _epoch_aux += aux_ce
                    _epoch_batches += 1

                    if i % 100 == 0:
                        print(f"Train {i} {self.batch_size*i/len(self.dataset)*100:.1f}%",
                              f"acc:{acc:.4f} kl:{kl:.5f} ent:{entropy:.4f} vloss:{value_loss:.4f} aux:{aux_ce:.4f}",
                              f"ent_w:{self.ppo_entropy_weight:.3f} ent_ema:{self.entropy_ema:.4f}")

                    # if epoch == 0 and i == 0:
                    #     state_batch, ref_probs_batch, log_probs_old_batch, actions_batch, prev_actions_batch, R_batch, _is_terminal, _availables, v_next_batch = data
                    #     print("R_batch:", R_batch)
                    #     print("v_next_batch:", v_next_batch)
                    #     print("actions_batch:", actions_batch)
                    #     print("terminal:", _is_terminal)

                    if math.isnan(kl) or math.isnan(acc) or math.isnan(entropy) or math.isnan(value_loss) or math.isnan(aux_ce) or \
                       math.isinf(kl) or math.isinf(acc) or math.isinf(entropy) or math.isinf(value_loss) or math.isinf(aux_ce):
                        msg = f"LOSS NaN/Inf | epoch {epoch+1} step {i}: acc={acc} kl={kl} entropy={entropy} vloss={value_loss} aux={aux_ce}"
                        print(f"\n[ROLLBACK] {msg}")
                        log_nan(msg)
                        # 从最佳模型目录还原（找方块数最大的子目录）
                        best_dirs = [d for d in os.listdir(model_dir)
                                     if os.path.isdir(os.path.join(model_dir, d)) and d.replace('.', '').isdigit()]
                        if best_dirs:
                            best_dirs.sort(key=lambda x: float(x), reverse=True)
                            best_dir = os.path.join(model_dir, best_dirs[0])
                            restore_model = os.path.join(best_dir, 'model.pth')
                            restore_train = os.path.join(best_dir, 'train.json')
                            if os.path.exists(restore_model):
                                print(f"[ROLLBACK] restoring from best dir: {best_dir}")
                                shutil.copy2(restore_model, model_file)
                                if os.path.exists(restore_train):
                                    shutil.copy2(restore_train, train_file)
                                self.policy_net = PolicyNet(
                                    GAME_WIDTH, GAME_HEIGHT, GAME_ACTIONS_NUM, model_file=model_file, l2_const=1e-4
                                )
                        return
                e_acc = _epoch_acc / max(_epoch_batches, 1)
                e_kl  = _epoch_kl  / max(_epoch_batches, 1)
                e_ent = _epoch_ent / max(_epoch_batches, 1)
                e_vl  = _epoch_vl  / max(_epoch_batches, 1)
                e_aux = _epoch_aux / max(_epoch_batches, 1)
                print(f"epoch {epoch+1} done: acc={e_acc:.4f} kl={e_kl:.5f} entropy={e_ent:.4f} vloss={e_vl:.4f} aux={e_aux:.4f}")

            avg_acc = _sum_acc / max(_num_batches, 1)
            avg_kl  = _sum_kl  / max(_num_batches, 1)
            avg_ent = _sum_ent / max(_num_batches, 1)
            avg_aux = _sum_aux / max(_num_batches, 1)

            # 训练结束后才更新 entropy_weight，供下一轮 train 使用
            # 目标熵：target_entropy = -scale × ln(|A|)，离散空间类比
            # 5 动作，scale=0.5~0.7 → target ≈ 0.8~1.13
            # 经验：0.8~1.0 折中；<0.5 策略定型；>1.3 基本随机
            entropy_diff = self.entropy_target - float(avg_ent)
            # 更新 entropy EMA
            self.entropy_ema = self.entropy_ema * 0.9 + avg_ent * 0.1
            # if entropy_diff < 0.2:  # 只在低于目标熵 < 0.2 时调整 也就是低于0.8
            #     adjust = 1.0 + 0.001 * entropy_diff  # 比例控制
            #     self.ppo_entropy_weight = float(np.clip(self.ppo_entropy_weight * adjust, 0.01, 1.0))
            # elif entropy_diff < 0:  # 高于目标熵 > 0 时调整 也就是高于1.0
            
            # 检查最后 10 笔历史数据的 entropy 趋势
            train_state_for_history = read_train_state()
            history = train_state_for_history.get("history", [])
            should_decrease = False
            if len(history) >= 10:
                # 取最后 10 笔数据的 entropy
                recent_entropies = [h.get("train_entropy", 0) for h in history[-10:]]
                # 用线性回归算斜率，slope > 0 表示上升趋势
                x = np.arange(len(recent_entropies))
                slope, _ = np.polyfit(x, recent_entropies, 1)
                if slope > 0:
                    should_decrease = True
                    print(f"  entropy trend: slope={slope:.4f} (not rising), last 10 = {[f'{e:.4f}' for e in recent_entropies]}")

            # 如果没有下降趋势，则降低 entropy_weight，避免过度随机化
            if should_decrease:
                adjust = 0.999 # 1.0 + 0.001 * entropy_diff
                self.ppo_entropy_weight = float(np.clip(self.ppo_entropy_weight * adjust, 0.01, 1.0))
                print(f"  decreasing entropy_weight: {self.ppo_entropy_weight:.4f}")

            print(f"entropy update: avg_ent={avg_ent:.4f} ema={self.entropy_ema:.4f} "
                  f"diff={entropy_diff:.4f} ent_w={self.ppo_entropy_weight:.3f}")
            avg_vl  = _sum_vl  / max(_num_batches, 1)

            self.policy_net.save_model(model_file)

            # KL 散度：使用训练循环的平均 KL
            train_state = read_train_state()
            alpha = 0.1
            m = train_state["metrics"]
            m["train_acc"]     = round(m.get("train_acc",     0) * (1 - alpha) + avg_acc * alpha, 5)
            m["train_kl"]      = round(m.get("train_kl",      0) * (1 - alpha) + avg_kl  * alpha, 5)
            m["train_entropy"] = round(m.get("train_entropy", 0) * (1 - alpha) + avg_ent * alpha, 5)
            m["train_vloss"]   = round(m.get("train_vloss",   0) * (1 - alpha) + avg_vl  * alpha, 5)
            m["train_aux_ce"]  = round(m.get("train_aux_ce",  0) * (1 - alpha) + avg_aux * alpha, 5)
            m["gae_mean"]      = round(self.dataset.gae_mean, 5)
            m["gae_std"]       = round(self.dataset.gae_std, 5)
            # lr_multiplier 调整使用 EMA 平滑后的 train_kl
            set_train_value(train_state, "kl", avg_kl, alpha)
            total_kl = train_state["training"]["kl"]

            if total_kl > self.kl_targ * 2:
                self.lr_multiplier /= 1.1
            elif total_kl < self.kl_targ / 2:
                self.lr_multiplier *= 1.1
            self.lr_multiplier = np.clip(self.lr_multiplier, 0.1, 3.0)

            train_state["training"]["lr_multiplier"] = float(self.lr_multiplier)
            train_state["training"]["entropy_weight"] = float(self.ppo_entropy_weight)
            train_state["training"]["entropy_ema"] = float(self.entropy_ema)
            train_state["counters"]["train"] += 1
            train_state["counters"]["_train"] += 1
            save_train_state(train_state)
            print(f"train EMA: acc={m['train_acc']:.4f} kl={m['train_kl']:.5f} entropy={m['train_entropy']:.4f} vloss={m['train_vloss']:.4f}")

            print(f"kl:{kl:.6f} vs {self.kl_targ} lr_multiplier:{self.lr_multiplier} "
                  f"lr:{self.learn_rate * self.lr_multiplier}")

        except KeyboardInterrupt:
            print('quit')


if __name__ == '__main__':
    print('start PPO training', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    training = PPOTrain()
    training.run()
    print('end PPO training', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
