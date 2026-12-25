"""
Five Representative Cross-Paradigm Baseline Schedulers for Cloud & Cloud-Edge DAG Workflows:
  1. MOHEFT   - Multi-Objective / Deadline-Aware HEFT List Heuristic (Durillo et al., FGCS / Cluster Comput.)
  2. C-EA     - Feasibility-First Constrained Evolutionary Scheduler (Deb's Rule + Topological Priority/VM EA)
  3. QL-EA    - Tabular Q-Learning Assisted Evolutionary Scheduler (9-State x 4-Operator Adaptive EA)
  4. DAG-DQN  - Deep Q-Network Constructive DAG Scheduler (Experience Replay + Target Net + Shaped Step Rewards)
  5. DAG-PPO  - Proximal Policy Optimization Actor-Critic DAG Scheduler (Clipped Surrogate + Value Critic)

All iterative algorithms strictly respect `env.eval_count <= max_evals` on the exact same environment.
"""

from __future__ import annotations
import numpy as np
from environments import BaseDAGSchedulingEnv
from pd_ceac import (
    N_FEAT,
    CrossVMPolicyNet,
    extract_task_vm_features,
    is_better_schedule,
    run_pd_ceac,
    _format_result,
)


# ==============================================================================
# 1. MOHEFT (Pareto Beam List-Scheduling Heuristic under SLA Deadline)
# ==============================================================================

def run_moheft(env: BaseDAGSchedulingEnv, beam_width: int = 25) -> dict:
    """
    MOHEFT heuristic: traverses tasks in descending upward rank order, maintaining up to `beam_width`
    non-dominated partial schedules trading off partial makespan vs. cumulative cost-energy footprint,
    then evaluates the complete candidate schedules (strictly counted in `env.eval_count`).
    """
    env.reset_eval_count()
    n = env.n_tasks
    K = env.K
    order = np.argsort(-env.rank_u + 1e-9 * env.dag.release_times, kind="mergesort").astype(np.int32)

    speed = env.pool["speed"]
    price = env.pool["price"]
    p_act = env.pool["p_act"]
    p_idle = env.pool["p_idle"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    net_cost_mat = env.pool["net_cost_mat"]
    net_power = float(env.pool["net_power"])
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol
    rel = env.dag.release_times
    runtimes = env.dag.runtimes

    # Each partial state: (vm_assign, ft, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, cum_comm_c, cum_comm_t, cur_mk, cur_j)
    init_state = (
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.float64),
        np.zeros(K, dtype=np.float64),
        np.full(K, np.inf, dtype=np.float64),
        np.zeros(K, dtype=np.float64),
        np.zeros(K, dtype=np.float64),
        np.zeros(K, dtype=bool),
        0.0,
        0.0,
        0.0,
        0.0,
    )
    beam = [init_state]

    for idx in range(n):
        t = int(order[idx])
        f_vms = env.feasible_vms[t]
        p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
        candidates = []

        # Lazy-copy candidate specs: (b_idx, k, ready, et, fin, add_cc, add_ct, new_mk, j_est)
        specs = []
        for b_idx, st_tuple in enumerate(beam):
            vm_a, ft_a, avail_a, fst_a, lft_a, busy_a, used_a, cc_a, ct_a, mk_a, j_prev = st_tuple
            for k_raw in f_vms:
                k = int(k_raw)
                ready = max(avail_a[k], rel[t])
                add_cc = 0.0
                add_ct = 0.0
                for ptr in range(p0, p1):
                    p = int(pred_idx[ptr])
                    hp = int(vm_a[p])
                    arr = ft_a[p]
                    if hp != k and pred_vol[ptr] > 0.0:
                        tt = lat[hp, k] + pred_vol[ptr] / bw[hp, k]
                        arr += tt
                        add_cc += pred_vol[ptr] * net_cost_mat[hp, k]
                        add_ct += tt
                    if arr > ready:
                        ready = arr
                et = runtimes[t] / speed[k]
                fin = ready + et
                new_mk = max(mk_a, fin)

                # O(1) incremental delta cost/energy instead of copying K arrays per candidate!
                old_l = max(np.ceil(lft_a[k] - fst_a[k]), busy_a[k]) if used_a[k] else 0.0
                nf = min(fst_a[k], ready) if used_a[k] else ready
                nl = max(lft_a[k], fin) if used_a[k] else fin
                nb = busy_a[k] + et
                new_l = max(np.ceil(nl - nf), nb)
                dl = new_l - old_l
                di = dl - et
                dc_k = price[k] * dl + add_cc
                de_k = (p_act[k] * et + p_idle[k] * di + net_power * add_ct) * 0.001
                dj_k = env.w_cost * (dc_k / env.C_heft) + env.w_energy * (de_k / env.E_heft)
                specs.append((b_idx, k, ready, et, fin, add_cc, add_ct, new_mk, j_prev + dj_k))

        if len(specs) > beam_width:
            objs_2d = np.array([[s[7], s[8]] for s in specs], dtype=np.float64)
            chosen_specs = _prune_2d_beam(specs, objs_2d, beam_width)
        else:
            chosen_specs = specs

        new_beam = []
        for b_idx, k, ready, et, fin, add_cc, add_ct, new_mk, j_est in chosen_specs:
            vm_a, ft_a, avail_a, fst_a, lft_a, busy_a, used_a, cc_a, ct_a, _, _ = beam[b_idx]
            vm_n = vm_a.copy()
            vm_n[t] = k
            ft_n = ft_a.copy()
            ft_n[t] = fin
            avail_n = avail_a.copy()
            avail_n[k] = fin
            fst_n = fst_a.copy()
            lft_n = lft_a.copy()
            busy_n = busy_a.copy()
            used_n = used_a.copy()
            busy_n[k] += et
            if not used_n[k] or ready < fst_n[k]:
                fst_n[k] = ready
            if not used_n[k] or fin >= lft_n[k]:
                lft_n[k] = fin
            used_n[k] = True
            new_beam.append((vm_n, ft_n, avail_n, fst_n, lft_n, busy_n, used_n, cc_a + add_cc, ct_a + add_ct, new_mk, j_est))
        beam = new_beam

    best = None
    history = []
    for cand in beam:
        res = env.evaluate_schedule(order, cand[0], count_eval=True, return_details=True)
        if best is None or is_better_schedule(res, best):
            best = res
        history.append(best["j_sla"])

    return _format_result(best, env.eval_count, history)


def _prune_2d_beam(candidates: list, objs: np.ndarray, width: int) -> list:
    """Fast 2D Pareto non-dominated sorting + crowding distance pruning."""
    m = len(candidates)
    order_idx = np.lexsort((objs[:, 1], objs[:, 0]))
    selected: list[int] = []
    remaining = list(order_idx)

    while len(selected) < width and len(remaining) > 0:
        # Extract current 2D skyline in O(|remaining|) since sorted by objs[:, 0]
        front = []
        min_f2 = np.inf
        next_rem = []
        for idx in remaining:
            if objs[idx, 1] < min_f2 - 1e-12:
                front.append(idx)
                min_f2 = objs[idx, 1]
            else:
                next_rem.append(idx)
        if len(selected) + len(front) <= width:
            selected.extend(front)
            remaining = next_rem
        else:
            need = width - len(selected)
            if need <= 2 or len(front) <= 2:
                selected.extend(front[:need])
            else:
                # Uniformly spaced crowding selection along the sorted 2D front
                picks = np.linspace(0, len(front) - 1, need).round().astype(int)
                selected.extend([front[p] for p in picks])
            break
    return [candidates[i] for i in selected]


# ==============================================================================
# 2 & 3. C-EA and QL-EA (Pure Evolutionary & Tabular Q-Learning Evolutionary)
# ==============================================================================

def run_cea(env: BaseDAGSchedulingEnv, max_evals: int = 800, seed: int = 42) -> dict:
    """Feasibility-First Constrained Evolutionary Scheduler (Deb's Rule + Priority/VM EA)."""
    return run_pd_ceac(env, max_evals=max_evals, seed=seed, variant="wo_rl")


def run_qlea(env: BaseDAGSchedulingEnv, max_evals: int = 800, seed: int = 42) -> dict:
    """Tabular Q-Learning Assisted Evolutionary Scheduler (9-State x 4-Operator Q-Learning EA)."""
    return run_pd_ceac(env, max_evals=max_evals, seed=seed, variant="tabular_ql")


# ==============================================================================
# 4. DAG-DQN (Deep Q-Network Constructive DAG Scheduler)
# ==============================================================================

class SimpleQNet:
    """2-layer Deep Q-Network Q_omega(phi_{t,k}) with target network and Adam optimizer."""

    def __init__(self, n_feat: int = N_FEAT, n_hid: int = 24, lr: float = 0.012, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / n_feat), size=(n_feat, n_hid))
        self.b1 = np.zeros(n_hid, dtype=np.float64)
        self.W2 = rng.normal(0.0, 0.15, size=(n_hid, 1))
        self.lr = lr
        self.t_step = 0
        self._m = {"W1": np.zeros_like(self.W1), "b1": np.zeros_like(self.b1), "W2": np.zeros_like(self.W2)}
        self._v = {"W1": np.zeros_like(self.W1), "b1": np.zeros_like(self.b1), "W2": np.zeros_like(self.b2 if hasattr(self, "b2") else self.W2)}
        self._v = {k: np.zeros_like(v) for k, v in self._m.items()}

    def copy_from(self, other: "SimpleQNet") -> None:
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()

    def predict(self, Phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H = np.tanh(Phi @ self.W1 + self.b1)
        q = (H @ self.W2).ravel()
        return q, H

    def train_batch(self, X_phi: np.ndarray, targets: np.ndarray) -> None:
        """Vectorized MSE Bellman update on batch of (B, n_feat) selected action features."""
        H = np.tanh(X_phi @ self.W1 + self.b1)
        pred = (H @ self.W2).ravel()
        err = np.clip(pred - targets, -5.0, 5.0)  # Huber-like gradient clip
        B = max(len(targets), 1)
        dz = (err / float(B))[:, None]
        gW2 = H.T @ dz
        dH = dz @ self.W2.T
        dpre = dH * (1.0 - H * H)
        gW1 = X_phi.T @ dpre
        gb1 = np.sum(dpre, axis=0)

        self.t_step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for name, param, g in (("W1", self.W1, gW1), ("b1", self.b1, gb1), ("W2", self.W2, gW2)):
            self._m[name] = b1 * self._m[name] + (1.0 - b1) * g
            self._v[name] = b2 * self._v[name] + (1.0 - b2) * (g * g)
            mh = self._m[name] / (1.0 - b1**self.t_step)
            vh = self._v[name] / (1.0 - b2**self.t_step)
            param -= self.lr * mh / (np.sqrt(vh) + eps)


def run_dag_dqn(env: BaseDAGSchedulingEnv, max_evals: int = 800, seed: int = 42) -> dict:
    """
    Deep Q-Network (DQN) constructive DAG scheduler with shaped marginal cost/sub-deadline
    step rewards, experience replay buffer, and periodic target-network synchronization.
    """
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    n = env.n_tasks
    K = env.K
    order = np.argsort(-env.rank_u + 1e-9 * env.dag.release_times, kind="mergesort").astype(np.int32)

    q_net = SimpleQNet(n_feat=N_FEAT, n_hid=24, lr=0.010, seed=seed + 11)
    target_net = SimpleQNet(n_feat=N_FEAT, n_hid=24, lr=0.010, seed=seed + 11)
    target_net.copy_from(q_net)

    # Ring replay buffer storing (phi_chosen, reward, next_Phi, next_mask, done)
    max_buf = 3000
    replay: list[tuple[np.ndarray, float, np.ndarray | None, np.ndarray | None, bool]] = []
    ptr_buf = 0

    best = None
    history = []
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol
    gamma = 0.98

    ep = 0
    while env.eval_count < max_evals:
        ep += 1
        progress = env.eval_count / float(max_evals)
        eps_exp = 0.0 if (env.eval_count + 3 >= max_evals) else max(0.04, 0.40 * (1.0 - 0.85 * progress))

        vm_avail = np.zeros(K, dtype=np.float64)
        vm_first_st = np.full(K, np.inf, dtype=np.float64)
        vm_last_ft = np.zeros(K, dtype=np.float64)
        vm_busy = np.zeros(K, dtype=np.float64)
        vm_used = np.zeros(K, dtype=bool)
        ft = np.zeros(n, dtype=np.float64)
        vm_assign = np.zeros(n, dtype=np.int32)

        ep_steps = []
        for idx in range(n):
            t = int(order[idx])
            mask = env.allowed_mask[t]
            f_vms = env.feasible_vms[t]
            Phi, dj, f0, f2, _ = extract_task_vm_features(
                env, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign, lambda_dual=1.5
            )
            if rng.random() < eps_exp:
                k = int(rng.choice(f_vms))
            else:
                q_vals, _ = q_net.predict(Phi)
                q_masked = np.where(mask, q_vals, -1e9)
                k = int(np.argmax(q_masked))

            ready_k = max(vm_avail[k], env.dag.release_times[t])
            p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
            for ptr in range(p0, p1):
                p = int(pred_idx[ptr])
                hp = int(vm_assign[p])
                arr = ft[p]
                if hp != k and pred_vol[ptr] > 0.0:
                    arr += lat[hp, k] + pred_vol[ptr] / bw[hp, k]
                if arr > ready_k:
                    ready_k = arr
            et_k = env.dag.runtimes[t] / speed[k]
            ft_k = ready_k + et_k
            vm_assign[t] = k
            ft[t] = ft_k
            vm_avail[k] = ft_k
            vm_busy[k] += et_k
            if not vm_used[k] or ready_k < vm_first_st[k]:
                vm_first_st[k] = ready_k
            if not vm_used[k] or ft_k >= vm_last_ft[k]:
                vm_last_ft[k] = ft_k
            vm_used[k] = True

            # Shaped immediate step reward
            step_r = -float(dj[k]) * float(n) * 0.25 - 1.5 * float(f2[k])
            ep_steps.append((Phi[k].copy(), step_r, Phi, mask))

        res = env.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
        if best is None or is_better_schedule(res, best):
            best = res
        history.append(best["j_sla"])

        # Add terminal SLA penalty to last transition and push subsampled transitions into replay
        term_pen = -env.sla_penalty_weight * res["cv"]
        stride = max(1, n // 40)  # keep CPU fast on 1000-task workflows
        for s_i in range(0, n, stride):
            phi_k, r_s, _, _ = ep_steps[s_i]
            is_last = (s_i + stride) >= n
            if is_last:
                item = (phi_k, r_s + term_pen, None, None, True)
            else:
                _, _, next_Phi, next_mask = ep_steps[s_i + stride]
                item = (phi_k, r_s, next_Phi, next_mask, False)
            if len(replay) < max_buf:
                replay.append(item)
            else:
                replay[ptr_buf] = item
                ptr_buf = (ptr_buf + 1) % max_buf

        if len(replay) >= 64 and ep % 2 == 0:
            b_idx = rng.choice(len(replay), size=64, replace=False)
            X_b = np.empty((64, N_FEAT), dtype=np.float64)
            Y_b = np.empty(64, dtype=np.float64)
            for bi, r_id in enumerate(b_idx):
                phi_k, r_s, n_Phi, n_mask, done = replay[int(r_id)]
                X_b[bi] = phi_k
                if done or n_Phi is None:
                    Y_b[bi] = r_s
                else:
                    qn, _ = target_net.predict(n_Phi)
                    Y_b[bi] = r_s + gamma * float(np.max(np.where(n_mask, qn, -1e9)))
            q_net.train_batch(X_b, Y_b)

        if ep % 12 == 0:
            target_net.copy_from(q_net)

    return _format_result(best, env.eval_count, history)


# ==============================================================================
# 5. DAG-PPO (Proximal Policy Optimization Actor-Critic DAG Scheduler)
# ==============================================================================

def run_dag_ppo(env: BaseDAGSchedulingEnv, max_evals: int = 800, seed: int = 42) -> dict:
    """
    Proximal Policy Optimization (PPO) Actor-Critic constructive DAG scheduler with clipped
    surrogate objective (eps = 0.2), state-value baseline V_psi(s_t), and Adam updates.
    """
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    n = env.n_tasks
    K = env.K
    order = np.argsort(-env.rank_u + 1e-9 * env.dag.release_times, kind="mergesort").astype(np.int32)

    actor = CrossVMPolicyNet(n_feat=N_FEAT, n_hid=24, lr=0.012, seed=seed + 23)
    # Remove domain skip initialization so DAG-PPO represents standard randomly initialized Actor-Critic PPO
    actor.w_skip[:] = 0.0
    critic = SimpleQNet(n_feat=N_FEAT, n_hid=24, lr=0.015, seed=seed + 29)

    best = None
    history = []
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol
    batch_eps = 8
    gamma = 0.99
    eps_clip = 0.20

    while env.eval_count < max_evals:
        cur_b = min(batch_eps, max_evals - env.eval_count)
        rollouts = []

        for b in range(cur_b):
            greedy_eval = (b == 0 and env.eval_count + 4 >= max_evals)
            vm_avail = np.zeros(K, dtype=np.float64)
            vm_first_st = np.full(K, np.inf, dtype=np.float64)
            vm_last_ft = np.zeros(K, dtype=np.float64)
            vm_busy = np.zeros(K, dtype=np.float64)
            vm_used = np.zeros(K, dtype=bool)
            ft = np.zeros(n, dtype=np.float64)
            vm_assign = np.zeros(n, dtype=np.int32)

            steps = []
            for idx in range(n):
                t = int(order[idx])
                mask = env.allowed_mask[t]
                Phi, dj, _, f2, _ = extract_task_vm_features(
                    env, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign, lambda_dual=1.8
                )
                probs, _, _ = actor.forward(Phi, mask, temp=1.0)
                if greedy_eval:
                    k = int(np.argmax(np.where(mask, probs, -1.0)))
                else:
                    k = int(rng.choice(K, p=probs))

                ready_k = max(vm_avail[k], env.dag.release_times[t])
                p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
                for ptr in range(p0, p1):
                    p = int(pred_idx[ptr])
                    hp = int(vm_assign[p])
                    arr = ft[p]
                    if hp != k and pred_vol[ptr] > 0.0:
                        arr += lat[hp, k] + pred_vol[ptr] / bw[hp, k]
                    if arr > ready_k:
                        ready_k = arr
                et_k = env.dag.runtimes[t] / speed[k]
                ft_k = ready_k + et_k
                vm_assign[t] = k
                ft[t] = ft_k
                vm_avail[k] = ft_k
                vm_busy[k] += et_k
                if not vm_used[k] or ready_k < vm_first_st[k]:
                    vm_first_st[k] = ready_k
                if not vm_used[k] or ft_k >= vm_last_ft[k]:
                    vm_last_ft[k] = ft_k
                vm_used[k] = True

                s_mean = np.mean(Phi[mask], axis=0)
                r_step = -float(dj[k]) - 0.8 * float(f2[k])
                steps.append([Phi, mask, k, float(probs[k]), s_mean, r_step])

            res = env.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
            if best is None or is_better_schedule(res, best):
                best = res
            history.append(best["j_sla"])

            # Add terminal SLA penalty and compute discounted returns-to-go G_t
            steps[-1][5] -= env.sla_penalty_weight * res["cv"]
            G = 0.0
            for s_idx in range(n - 1, -1, -1):
                G = steps[s_idx][5] + gamma * G
                steps[s_idx].append(G)
            rollouts.append(steps)

        # Subsample step transitions for fast CPU PPO update
        stride = max(1, n // 50)
        flat_steps = [st for ep_s in rollouts for st in ep_s[::stride]]
        S_mat = np.array([st[4] for st in flat_steps], dtype=np.float64)
        G_vec = np.array([st[6] for st in flat_steps], dtype=np.float64)
        V_pred, _ = critic.predict(S_mat)
        advs = G_vec - V_pred
        advs = (advs - np.mean(advs)) / max(float(np.std(advs)), 1e-5)

        # 2 epochs of Clipped PPO policy & value updates
        for _ in range(2):
            grads = actor.zero_grads()
            m_tot = max(len(flat_steps), 1)
            for st, adv in zip(flat_steps, advs):
                Phi, mask, k_act, old_p, _, _, _ = st
                probs, _, H = actor.forward(Phi, mask, temp=1.0)
                new_p = max(float(probs[k_act]), 1e-12)
                ratio = new_p / max(old_p, 1e-12)
                # Check if PPO clip is active
                clipped = (adv > 0 and ratio > 1.0 + eps_clip) or (adv < 0 and ratio < 1.0 - eps_clip)
                if not clipped:
                    one_hot = np.zeros_like(probs)
                    one_hot[k_act] = 1.0
                    # Gradient of -ratio * adv wrt logits: -(ratio * adv) * (one_hot - probs)
                    dL_dz = -float(ratio * adv) * (one_hot - probs) / float(m_tot)
                    # Add tiny entropy bonus -0.008 * dH_ent/dz
                    log_p = np.where(mask, np.log(np.maximum(probs, 1e-12)), 0.0)
                    ent_h = -float(np.sum(probs * log_p))
                    dEnt_dz = -probs * (log_p + ent_h)
                    dL_dz -= 0.008 * np.where(mask, dEnt_dz, 0.0) / float(m_tot)
                    actor.accumulate_step_grad(grads, Phi, H, dL_dz, temp=1.0)
            actor.backward_and_step(grads)
            critic.train_batch(S_mat, G_vec)

    return _format_result(best, env.eval_count, history)
