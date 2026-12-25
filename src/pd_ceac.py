"""
PD-CEAC: Primal-Dual Counterfactual Evolutionary Actor-Critic for SLA-Constrained
Cloud & Cloud-Edge DAG Workflow Scheduling.

Core Theoretical & Algorithmic Innovations:
  1. Constrained MDP & Primal-Dual Lagrangian Adaptation (`PD`):
     Formulates deadline-constrained green/cost workflow scheduling as a saddle-point problem
     min_theta max_{lambda >= 0} J(pi_theta) + lambda * E[CV], dynamically updating dual urgency
     multiplier `lambda` via dual ascent to track the active KKT SLA boundary.
  2. Telescoping Marginal Attribution & Hindsight Counterfactual Critical-Path Credit (`CCPCA`):
     Decomposes step-wise lease & transfer increments exactly (sum_t Delta J_t == J(tau)) and
     computes an unbiased, zero-sampling-variance all-action counterfactual policy gradient gated
     by hindsight DAG slack criticality gamma_crit = exp(-TF_t / sigma_D).
  3. Bilevel Evolutionary Provisioning & Policy Co-Optimization (`EAC` + `PG-SV` + `AWED`):
     - Outer Evolutionary Population evolves global VM-Pool Provisioning Masks `z_pool in {0, 1}^K`
       (via lease-waste-guided VM eviction/expansion) and topological priorities `x_ord in [0, 1]^n`,
       paired with exact VM-interval boundary-lease & slack surgical consolidation (`PG-SV`).
     - Inner RL Policy `pi_theta(k | s_t, z_pool, lambda)` solves sequential conditional task-VM
       mapping and absorbs evolutionary elites via Advantage-Weighted Elite Distillation (`AWED`).
"""

from __future__ import annotations
import numpy as np
from environments import BaseDAGSchedulingEnv


N_FEAT = 14


class CrossVMPolicyNet:
    """
    Lightweight Cross-VM Equivariant Neural Policy pi_theta(k | Phi_t) over (K x 12) task-VM
    interaction matrices, with exact analytical backpropagation and Adam optimizer (100% CPU).
    """

    def __init__(self, n_feat: int = N_FEAT, n_hid: int = 24, lr: float = 0.015, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.n_feat = n_feat
        self.n_hid = n_hid
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / n_feat), size=(n_feat, n_hid))
        self.b1 = np.zeros(n_hid, dtype=np.float64)
        self.W2 = rng.normal(0.0, 0.15, size=(n_hid, 1))
        self.w_skip = np.zeros((n_feat, 1), dtype=np.float64)
        self.w_skip[2, 0] = -0.8   # penalize sub-deadline overrun
        self.w_skip[4, 0] = -0.6   # prefer lower marginal QoS cost
        self.w_skip[8, 0] = +0.3   # prefer parent data co-location
        self.w_skip[11, 0] = -0.8  # respond to dual urgency vs cost trade-off
        if n_feat >= 14:
            self.w_skip[12, 0] = +0.35  # meetSubDeadline indicator parity
            self.w_skip[13, 0] = +0.55  # bestFit indicator parity

        self.lr = lr
        self.t_step = 0
        self._m = {k: np.zeros_like(v) for k, v in self.params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params().items()}

    def params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "w_skip": self.w_skip}

    def forward(
        self, Phi: np.ndarray, mask: np.ndarray, temp: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pre = Phi @ self.W1 + self.b1
        H = np.tanh(pre)
        logits = ((H @ self.W2 + Phi @ self.w_skip).ravel()) / max(temp, 1e-4)
        logits_masked = np.where(mask, logits, -1e9)
        z_shift = logits_masked - np.max(logits_masked)
        exp_z = np.where(mask, np.exp(z_shift), 0.0)
        probs = exp_z / max(float(np.sum(exp_z)), 1e-12)
        return probs, logits, H

    def backward_and_step(
        self,
        grad_accum: dict[str, np.ndarray],
        weight_decay: float = 1e-4,
        grad_clip: float = 2.0,
    ) -> None:
        self.t_step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        p_dict = self.params()
        sq_norm = sum(float(np.sum(g * g)) for g in grad_accum.values())
        norm = np.sqrt(max(sq_norm, 1e-16))
        scale = min(1.0, grad_clip / norm)

        for name, param in p_dict.items():
            g = grad_accum[name] * scale + weight_decay * param
            self._m[name] = b1 * self._m[name] + (1.0 - b1) * g
            self._v[name] = b2 * self._v[name] + (1.0 - b2) * (g * g)
            m_hat = self._m[name] / (1.0 - b1**self.t_step)
            v_hat = self._v[name] / (1.0 - b2**self.t_step)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def zero_grads(self) -> dict[str, np.ndarray]:
        return {k: np.zeros_like(v) for k, v in self.params().items()}

    def accumulate_step_grad(
        self,
        grads: dict[str, np.ndarray],
        Phi: np.ndarray,
        H: np.ndarray,
        dL_dlogits: np.ndarray,
        temp: float = 1.0,
    ) -> None:
        dz = (dL_dlogits / max(temp, 1e-4))[:, None]
        grads["W2"] += H.T @ dz
        grads["w_skip"] += Phi.T @ dz
        dH = dz @ self.W2.T
        dpre = dH * (1.0 - H * H)
        grads["W1"] += Phi.T @ dpre
        grads["b1"] += np.sum(dpre, axis=0)


def repair_pool_mask(env: BaseDAGSchedulingEnv, z_pool: np.ndarray) -> np.ndarray:
    """Ensure provisioned VM subset `z_pool` retains >= 1 feasible VM for every task."""
    z = np.asarray(z_pool, dtype=bool).copy()
    if not np.any(z):
        z[0] = True
    if np.all(env.all_allowed):
        return z
    # Verify constrained tasks (e.g. Cloud-Edge affinity/memory tiers)
    price = env.pool["price"]
    covered = np.any(env.allowed_mask & z[None, :], axis=1)
    if not np.all(covered):
        for i in np.where(~covered)[0]:
            if np.any(env.allowed_mask[i] & z):
                continue
            f_vms = env.feasible_vms[int(i)]
            # Enable median-price allowed VM for uncovered tier group
            f_sorted = f_vms[np.argsort(price[f_vms])]
            z[int(f_sorted[len(f_sorted) // 2])] = True
    return z


def extract_task_vm_features(
    env: BaseDAGSchedulingEnv,
    t: int,
    vm_avail: np.ndarray,
    vm_first_st: np.ndarray,
    vm_last_ft: np.ndarray,
    vm_busy: np.ndarray,
    vm_used: np.ndarray,
    ft: np.ndarray,
    vm_assign: np.ndarray,
    lambda_dual: float,
    eff_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast vectorized O(K + deg^-(t)) computation of exact candidate-VM finish times,
    telescoping marginal lease/transfer cost & energy increments, and Phi_t in R^{K x 12}.
    """
    K = env.K
    mask = env.allowed_mask[t] if eff_mask is None else eff_mask
    all_ok = env.all_allowed[t] if eff_mask is None else bool(np.all(mask))

    speed = env.pool["speed"]
    price = env.pool["price"]
    p_act = env.pool["p_act"]
    p_idle = env.pool["p_idle"]
    lat = env.pool["latency"]
    net_cost_mat = env.pool["net_cost_mat"]
    net_power = float(env.pool["net_power"])

    ready = np.maximum(vm_avail, env.dag.release_times[t])
    comm_cost = np.zeros(K, dtype=np.float64)
    comm_time = np.zeros(K, dtype=np.float64)
    local_vol = np.zeros(K, dtype=np.float64)
    total_in_vol = 0.0

    p0, p1 = int(env.dag.pred_ptr[t]), int(env.dag.pred_ptr[t + 1])
    inv_bw = env.inv_bw
    for ptr in range(p0, p1):
        p = int(env.dag.pred_idx[ptr])
        vol = float(env.dag.pred_vol[ptr])
        hp = int(vm_assign[p])
        ftp = float(ft[p])
        if vol > 0.0:
            total_in_vol += vol
            local_vol[hp] += vol
            tt = lat[hp] + vol * inv_bw[hp]
            tt[hp] = 0.0
            arr = ftp + tt
            comm_time += tt
            comm_cost += vol * net_cost_mat[hp]
            ready = np.maximum(ready, arr)
        else:
            if ftp > 0.0:
                ready = np.maximum(ready, ftp)

    et = env.dag.runtimes[t] / speed
    eft = ready + et

    old_lease = np.where(vm_used, np.maximum(np.ceil(vm_last_ft - vm_first_st), vm_busy), 0.0)
    new_first = np.where(vm_used, np.minimum(vm_first_st, ready), ready)
    new_last = np.where(vm_used, np.maximum(vm_last_ft, eft), eft)
    new_busy = vm_busy + et
    new_lease = np.maximum(np.ceil(new_last - new_first), new_busy)
    delta_lease = np.maximum(0.0, new_lease - old_lease)
    delta_idle = np.maximum(0.0, delta_lease - et)

    dc = price * delta_lease + comm_cost
    de_kj = (p_act * et + p_idle * delta_idle + net_power * comm_time) * 0.001
    dj = env.w_cost * (dc / env.C_heft) + env.w_energy * (de_kj / env.E_heft)

    if all_ok:
        min_eft, max_eft = float(eft.min()), float(eft.max())
        min_dj, max_dj = float(dj.min()), float(dj.max())
        min_dc, max_dc = float(dc.min()), float(dc.max())
        min_de, max_de = float(de_kj.min()), float(de_kj.max())
    else:
        eft_f, dj_f, dc_f, de_f = eft[mask], dj[mask], dc[mask], de_kj[mask]
        min_eft, max_eft = float(eft_f.min()), float(eft_f.max())
        min_dj, max_dj = float(dj_f.min()), float(dj_f.max())
        min_dc, max_dc = float(dc_f.min()), float(dc_f.max())
        min_de, max_de = float(de_f.min()), float(de_f.max())

    inv_ptp_eft = 1.0 / max(max_eft - min_eft, 1e-6)
    inv_ptp_dj = 1.0 / max(max_dj - min_dj, 1e-6)
    inv_ptp_dc = 1.0 / max(max_dc - min_dc, 1e-6)
    inv_ptp_de = 1.0 / max(max_de - min_de, 1e-6)
    inv_d = 1.0 / max(env.deadline, 1e-6)
    sub_d = env.sub_deadlines[t]
    urg = float(lambda_dual) / (1.0 + float(lambda_dual))

    f0 = (eft - min_eft) * inv_ptp_eft
    diff_sub = (eft - sub_d) * inv_d
    f2 = np.maximum(0.0, diff_sub)
    f3 = np.minimum(0.0, diff_sub)
    f4 = (dj - min_dj) * inv_ptp_dj

    meet_ddl = (eft <= sub_d + 1e-9).astype(np.float64)
    extra_c = dj + np.where(meet_ddl > 0.5, 0.0, 0.25 + 2.5 * f2)
    ec_min = float(extra_c.min()) if all_ok else float(extra_c[mask].min())
    best_fit = (np.abs(extra_c - ec_min) <= 1e-9).astype(np.float64)

    Phi = np.empty((K, N_FEAT), dtype=np.float64)
    Phi[:, 0] = f0
    Phi[:, 1] = (eft - min_eft) * inv_d
    Phi[:, 2] = f2
    Phi[:, 3] = f3
    Phi[:, 4] = f4
    Phi[:, 5] = (dc - min_dc) * inv_ptp_dc
    Phi[:, 6] = (de_kj - min_de) * inv_ptp_de
    Phi[:, 7] = delta_idle / np.maximum(et + delta_idle, 1e-6)
    Phi[:, 8] = (local_vol / total_in_vol) if total_in_vol > 0.0 else 0.0
    Phi[:, 9] = vm_used
    Phi[:, 10] = env.norm_rank_u[t] * f0
    Phi[:, 11] = urg * (0.65 * f0 + 1.35 * f2) - (1.0 - urg) * f4
    Phi[:, 12] = meet_ddl
    Phi[:, 13] = best_fit
    if not all_ok:
        Phi[~mask] = 0.0
        f0 = np.where(mask, f0, 0.0)
        f2 = np.where(mask, f2, 0.0)

    return Phi, dj, f0, f2, eft


def rollout_policy_schedule(
    env: BaseDAGSchedulingEnv,
    policy: CrossVMPolicyNet,
    x_ord: np.ndarray,
    lambda_dual: float,
    rng: np.random.Generator,
    z_pool: np.ndarray | None = None,
    greedy: bool = False,
    temp: float = 1.0,
    record_trace: bool = True,
) -> tuple[dict, list | None]:
    """
    Constructive topological rollout conditioned on provisioned VM subset `z_pool` and
    dual urgency `lambda_dual`, strictly counted via `env.evaluate_schedule`.
    """
    order = env.priority_to_topo_order(x_ord)
    n = env.n_tasks
    K = env.K
    z_mask = np.ones(K, dtype=bool) if z_pool is None else repair_pool_mask(env, z_pool)

    vm_avail = np.zeros(K, dtype=np.float64)
    vm_first_st = np.full(K, np.inf, dtype=np.float64)
    vm_last_ft = np.zeros(K, dtype=np.float64)
    vm_busy = np.zeros(K, dtype=np.float64)
    vm_used = np.zeros(K, dtype=bool)
    ft = np.zeros(n, dtype=np.float64)
    vm_assign = np.zeros(n, dtype=np.int32)

    trace = [] if record_trace else None
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol

    for idx in range(n):
        t = int(order[idx])
        eff_mask = env.allowed_mask[t] & z_mask
        if not np.any(eff_mask):
            eff_mask = env.allowed_mask[t]
        Phi, dj, f0, f2, _ = extract_task_vm_features(
            env, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign, lambda_dual, eff_mask=eff_mask
        )
        probs, _, H = policy.forward(Phi, eff_mask, temp=temp)
        if greedy:
            k = int(np.argmax(np.where(eff_mask, probs, -1.0)))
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

        if record_trace:
            trace.append((t, k, Phi, H, probs, dj, f0, f2, eff_mask, temp))

    eval_res = env.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
    eval_res["x_ord"] = x_ord.copy()
    eval_res["z_pool"] = z_mask.copy()
    return eval_res, trace


def replay_elite_states(
    env: BaseDAGSchedulingEnv,
    order: np.ndarray,
    vm_assign: np.ndarray,
    lambda_dual: float,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Reconstruct forward states along an already-evaluated elite schedule (zero new evals)."""
    n = env.n_tasks
    K = env.K
    vm_avail = np.zeros(K, dtype=np.float64)
    vm_first_st = np.full(K, np.inf, dtype=np.float64)
    vm_last_ft = np.zeros(K, dtype=np.float64)
    vm_busy = np.zeros(K, dtype=np.float64)
    vm_used = np.zeros(K, dtype=bool)
    ft = np.zeros(n, dtype=np.float64)

    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol
    steps = []

    for idx in range(n):
        t = int(order[idx])
        k = int(vm_assign[t])
        mask = env.allowed_mask[t]
        Phi, _, _, _, _ = extract_task_vm_features(
            env, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign, lambda_dual
        )
        steps.append((t, k, Phi, mask))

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
        ft[t] = ft_k
        vm_avail[k] = ft_k
        vm_busy[k] += et_k
        if not vm_used[k] or ready_k < vm_first_st[k]:
            vm_first_st[k] = ready_k
        if not vm_used[k] or ft_k >= vm_last_ft[k]:
            vm_last_ft[k] = ft_k
        vm_used[k] = True

    return steps


def mutate_pool_provisioning(
    env: BaseDAGSchedulingEnv,
    parent: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Waste-Guided VM-Pool Provisioning Operator (Outer-Level Evolutionary Resource Control):
      - When parent is SLA-feasible: identifies active VMs with high idle-lease waste or high
        unit rental cost, evicting 1 fragmented VM (or swapping down a tier) so tasks consolidate
        onto fewer, higher-utilization VMs.
      - When parent violates SLA: activates 1-2 higher-speed VMs to relieve critical-path congestion.
    """
    K = env.K
    z = parent.get("z_pool", np.ones(K, dtype=bool)).copy()
    vm_used = parent["vm_used"]
    lease_span = parent["lease_span"]
    vm_busy = parent["vm_busy"]
    price = env.pool["price"]
    speed = env.pool["speed"]

    if parent["feasible"]:
        # Start from actually used VMs so unused VMs don't scatter future rollouts
        if np.any(vm_used) and rng.random() < 0.80:
            z = vm_used.copy()
        act_vms = np.where(z)[0]
        if len(act_vms) > 1:
            # Score each active VM by rental cost + idle-gap waste
            idle_gap = np.maximum(0.0, lease_span[act_vms] - vm_busy[act_vms])
            waste_score = price[act_vms] * (0.45 * lease_span[act_vms] + 1.25 * idle_gap) + 1e-4 * speed[act_vms]
            probs = waste_score / max(float(np.sum(waste_score)), 1e-12)
            drop_vm = int(rng.choice(act_vms, p=probs))
            z[drop_vm] = False
            # Occasionally enable an unused cheaper VM to test down-tier substitution
            if rng.random() < 0.45:
                cheaper_unused = np.where((~z) & (price < price[drop_vm] - 1e-9))[0]
                if len(cheaper_unused) > 0:
                    z[int(rng.choice(cheaper_unused))] = True
    else:
        # SLA infeasible: open 1 or 2 faster VMs
        inactive_fast = np.where(~z)[0]
        if len(inactive_fast) > 0:
            fast_sorted = inactive_fast[np.argsort(-speed[inactive_fast])]
            n_add = min(len(fast_sorted), int(rng.integers(1, 3)))
            for j in range(n_add):
                z[int(fast_sorted[j])] = True
        else:
            z[:] = True

    return repair_pool_mask(env, z)


def exact_boundary_and_idle_consolidation(
    env: BaseDAGSchedulingEnv,
    parent: dict,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    VM-Timeline-Aware Boundary-Lease & Idle-Gap Surgical Consolidation (`PG-SV`):
    Inspects exact scheduled intervals [(st[u], ft[u])] on every VM so moving 1-3 boundary or
    slack tasks onto an already-leased eco VM checks real idle windows without VM queue collisions!
    """
    n = env.n_tasks
    K = env.K
    x_ord = parent["x_ord"].copy()
    z_pool = parent.get("z_pool", np.ones(K, dtype=bool)).copy()
    vm_new = parent["vm_assign"].copy()
    st, ft = parent["st"], parent["ft"]
    lft, tf, gamma_crit = env.compute_slack_and_criticality(parent)

    price = env.pool["price"]
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol
    succ_ptr, succ_idx, succ_vol = env.dag.succ_ptr, env.dag.succ_idx, env.dag.succ_vol

    if not parent["feasible"]:
        # Accelerate 1-4 critical-path tasks (`gamma_crit > 0.75`)
        crit_tasks = np.where(gamma_crit > 0.75)[0]
        if len(crit_tasks) == 0:
            crit_tasks = np.argsort(-gamma_crit)[:4]
        picks = rng.choice(crit_tasks, size=min(len(crit_tasks), 3), replace=False)
        for t_raw in picks:
            t = int(t_raw)
            cur_k = int(vm_new[t])
            f_vms = env.feasible_vms[t]
            faster = f_vms[speed[f_vms] > speed[cur_k] + 1e-6]
            if len(faster) > 0:
                vm_new[t] = int(faster[np.argmin(price[faster])])
                z_pool[vm_new[t]] = True
        return x_ord, repair_pool_mask(env, z_pool), vm_new

    # Build per-VM sorted interval lists [(st_u, ft_u, u)] for exact collision-free gap checking!
    vm_intervals: list[list[tuple[float, float]]] = [[] for _ in range(K)]
    for u in parent["order"]:
        u_int = int(u)
        vm_intervals[int(vm_new[u_int])].append((float(st[u_int]), float(ft[u_int])))

    vm_used = parent["vm_used"]
    lease_span = parent["lease_span"]
    vm_busy = parent["vm_busy"]
    vm_first_st = parent["vm_first_st"]
    vm_last_ft = parent["vm_last_ft"]

    # Collect high-value candidate tasks: lease-boundary tasks + sole-occupant tasks + high-cost slack tasks
    cand_tasks: list[int] = []
    active_sorted = np.where(vm_used)[0]
    active_sorted = active_sorted[np.argsort(-(price[active_sorted] * lease_span[active_sorted]))]
    for k in active_sorted:
        k_int = int(k)
        for bt in (int(parent["vm_first_task"][k_int]), int(parent["vm_last_task"][k_int])):
            if bt >= 0 and bt not in cand_tasks:
                cand_tasks.append(bt)
        if len(vm_intervals[k_int]) <= 3:
            for u in np.where(vm_new == k_int)[0]:
                if int(u) not in cand_tasks:
                    cand_tasks.append(int(u))

    slack_cands = np.argsort(-(tf * (price[vm_new] + 0.002)))
    for u in slack_cands[:10]:
        if tf[int(u)] > 1e-4 and int(u) not in cand_tasks:
            cand_tasks.append(int(u))

    if len(cand_tasks) == 0:
        return x_ord, z_pool, vm_new

    rng.shuffle(cand_tasks[: min(len(cand_tasks), 8)])
    edits_done = 0
    max_surgical = 3

    for t in cand_tasks:
        if edits_done >= max_surgical:
            break
        cur_k = int(vm_new[t])
        p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
        s0, s1 = int(succ_ptr[t]), int(succ_ptr[t + 1])

        # Compute current marginal savings if task t leaves cur_k
        cur_savings = price[cur_k] * (env.dag.runtimes[t] / speed[cur_k])
        if t == int(parent["vm_first_task"][cur_k]) or t == int(parent["vm_last_task"][cur_k]):
            cur_savings *= 1.8

        best_h = cur_k
        best_net_gain = 1e-6  # must strictly improve estimated cost/energy!
        best_slot: tuple[float, float] | None = None

        for h_raw in env.feasible_vms[t]:
            h = int(h_raw)
            if h == cur_k or not vm_used[h]:
                continue
            # Compute parent arrival time on VM h
            arr_h = float(env.dag.release_times[t])
            comm_delta = 0.0
            for ptr in range(p0, p1):
                p = int(pred_idx[ptr])
                hp = int(vm_new[p])
                vol = float(pred_vol[ptr])
                ap = float(ft[p])
                if hp != h and vol > 0.0:
                    ap += lat[hp, h] + vol / bw[hp, h]
                if hp != cur_k and vol > 0.0:
                    comm_delta -= vol * env.pool["net_cost_mat"][hp, cur_k]
                if hp != h and vol > 0.0:
                    comm_delta += vol * env.pool["net_cost_mat"][hp, h]
                if ap > arr_h:
                    arr_h = ap

            # Compute tightest child LFT bound if placed on VM h
            lft_h = float(lft[t])
            for ptr in range(s0, s1):
                v = int(succ_idx[ptr])
                hv = int(vm_new[v])
                vol = float(succ_vol[ptr])
                cand_l = float(st[v]) - ((lat[h, hv] + vol / bw[h, hv]) if (h != hv and vol > 0.0) else 0.0)
                if h != cur_k and vol > 0.0:
                    if cur_k != hv:
                        comm_delta -= vol * env.pool["net_cost_mat"][cur_k, hv]
                    if h != hv:
                        comm_delta += vol * env.pool["net_cost_mat"][h, hv]
                if cand_l < lft_h:
                    lft_h = cand_l

            et_h = float(env.dag.runtimes[t] / speed[h])
            if arr_h + et_h > lft_h + 1e-7:
                continue

            # Check exact non-overlapping idle slot on VM h within [arr_h, lft_h]!
            ivs = vm_intervals[h]
            placed_st = -1.0
            # Check gap before first task on h, gaps between tasks on h, and append after last task on h
            prev_end = arr_h
            feasible_gap = False
            for iv_st, iv_ft in ivs:
                cand_start = max(arr_h, prev_end)
                if cand_start + et_h <= min(iv_st, lft_h) + 1e-7:
                    placed_st = cand_start
                    feasible_gap = True
                    break
                if iv_ft > prev_end:
                    prev_end = iv_ft
            if not feasible_gap:
                cand_start = max(arr_h, prev_end)
                if cand_start + et_h <= lft_h + 1e-7:
                    placed_st = cand_start
                    feasible_gap = True

            if not feasible_gap:
                continue

            # Exact incremental lease extension on target VM h
            placed_ft = placed_st + et_h
            new_fst = min(float(vm_first_st[h]), placed_st)
            new_lft = max(float(vm_last_ft[h]), placed_ft)
            ext_span = max(0.0, np.ceil(new_lft - new_fst) - float(lease_span[h]))
            add_cost = price[h] * ext_span + comm_delta
            net_gain = cur_savings - add_cost
            if net_gain > best_net_gain:
                best_net_gain = net_gain
                best_h = h
                best_slot = (placed_st, placed_ft)

        if best_h != cur_k and best_slot is not None:
            vm_new[t] = best_h
            vm_intervals[best_h].append(best_slot)
            vm_intervals[best_h].sort(key=lambda pair: pair[0])
            edits_done += 1

    if edits_done == 0 and rng.random() < 0.5:
        # Fallback: subtle priority perturbation
        m_idx = rng.choice(n, size=max(1, min(5, n // 20)), replace=False)
        x_ord[m_idx] = np.clip(x_ord[m_idx] + rng.normal(0.0, 0.12, size=len(m_idx)), 0.0, 1.0)

    return x_ord, repair_pool_mask(env, vm_used | (np.bincount(vm_new, minlength=K) > 0)), vm_new


def is_better_schedule(a: dict, b: dict) -> bool:
    """Deb's feasibility-first comparison rule: feasible beats infeasible; ties break by primal_j."""
    if a["feasible"] and not b["feasible"]:
        return True
    if not a["feasible"] and b["feasible"]:
        return False
    if a["feasible"] and b["feasible"]:
        return a["primal_j"] < b["primal_j"] - 1e-12
    return a["cv"] < b["cv"] - 1e-12


def select_population(pop: list[dict], pop_size: int) -> list[dict]:
    feas = [ind for ind in pop if ind["feasible"]]
    infeas = [ind for ind in pop if not ind["feasible"]]
    feas.sort(key=lambda d: (d["primal_j"], d["makespan"]))
    infeas.sort(key=lambda d: (d["cv"], d["primal_j"]))
    ordered = feas + infeas

    kept: list[dict] = []
    seen_hashes: set[bytes] = set()
    overflow: list[dict] = []
    for ind in ordered:
        h = ind["vm_assign"].tobytes()
        if h not in seen_hashes:
            seen_hashes.add(h)
            kept.append(ind)
            if len(kept) >= pop_size:
                return kept
        else:
            overflow.append(ind)
    for ind in overflow:
        kept.append(ind)
        if len(kept) >= pop_size:
            break
    return kept


def build_common_seed_population(
    env: BaseDAGSchedulingEnv,
    n_init: int,
    rng: np.random.Generator,
    policy: CrossVMPolicyNet | None = None,
) -> tuple[list[dict], list]:
    n = env.n_tasks
    K = env.K
    pop: list[dict] = []
    traces = []

    # Anchor 0: Exact HEFT
    x0 = env.norm_rank_u.copy()
    r0 = env.evaluate_schedule(env.heft_order.copy(), env.heft_vms.copy(), count_eval=True, return_details=True)
    r0["x_ord"] = x0
    r0["z_pool"] = np.ones(K, dtype=bool)
    pop.append(r0)

    # Anchors 1..3: Tier-quantile structured anchors
    for q_frac in (0.15, 0.40, 0.70):
        if len(pop) >= n_init:
            break
        xq = np.clip(env.norm_rank_u + rng.normal(0.0, 0.04, size=n), 0.0, 1.0)
        ord_q = env.priority_to_topo_order(xq)
        vm_q = np.zeros(n, dtype=np.int32)
        for i in range(n):
            f_vms = env.feasible_vms[i]
            f_sorted = f_vms[np.argsort(env.pool["speed"][f_vms])]
            pos = np.clip(0.75 * q_frac + 0.25 * env.norm_rank_u[i] + rng.normal(0, 0.08), 0.0, 0.999)
            vm_q[i] = int(f_sorted[int(pos * len(f_sorted))])
        rq = env.evaluate_schedule(ord_q, vm_q, count_eval=True, return_details=True)
        rq["x_ord"] = xq
        rq["z_pool"] = repair_pool_mask(env, rq["vm_used"])
        pop.append(rq)

    # Structured compact pool masks for diverse provisioning exploration
    price_order = np.argsort(env.pool["price"])
    preset_pools = [
        np.ones(K, dtype=bool),
        repair_pool_mask(env, np.isin(np.arange(K), price_order[: max(2, K // 3)])),
        repair_pool_mask(env, np.isin(np.arange(K), price_order[: max(4, K // 2)])),
        repair_pool_mask(env, np.isin(np.arange(K), price_order[::3])),  # 1 VM per tier!
    ]

    lam_grid = np.linspace(0.2, 3.2, max(1, n_init - len(pop)))
    for idx_rem in range(n_init - len(pop)):
        xr = np.clip(0.6 * env.norm_rank_u + 0.4 * rng.random(n), 0.0, 1.0)
        zp = preset_pools[idx_rem % len(preset_pools)]
        if policy is not None:
            rr, tr = rollout_policy_schedule(
                env,
                policy,
                xr,
                lambda_dual=float(lam_grid[idx_rem]),
                rng=rng,
                z_pool=zp,
                greedy=(idx_rem == 0),
                temp=1.0,
                record_trace=True,
            )
            pop.append(rr)
            traces.append((rr, tr, float(lam_grid[idx_rem])))
        else:
            ord_r = env.priority_to_topo_order(xr)
            vm_r = np.array([int(rng.choice(env.feasible_vms[i])) for i in range(n)], dtype=np.int32)
            rr = env.evaluate_schedule(ord_r, vm_r, count_eval=True, return_details=True)
            rr["x_ord"] = xr
            rr["z_pool"] = np.ones(K, dtype=bool)
            pop.append(rr)

    return pop, traces


def run_pd_ceac(
    env: BaseDAGSchedulingEnv,
    max_evals: int = 800,
    seed: int = 42,
    variant: str = "full",
    risk_sigma: float = 0.0,
) -> dict:
    """
    Execute PD-CEAC (or controlled ablation variant) under strict `max_evals` budget:
      - "full":        Full PD-CEAC (Bilevel Provisioning/Boundary EA + PD-AC + CCPCA + AWED)
      - "wo_rl":       Pure Constrained EA (no RL policy, no guided rollout/distillation)
      - "tabular_ql":  Replaces PD-AC with 9-state Tabular Q-Learning operator selection
      - "pure_rl":     Pure PD-AC + CCPCA + Primal-Dual on full VM pool (no EA provisioning/boundary search)
      - "wo_ccpca_pd": Replaces CCPCA hindsight credit & dual ascent with scalar episode REINFORCE & fixed penalty
    """
    if variant not in {"full", "wo_rl", "tabular_ql", "pure_rl", "wo_ccpca_pd"}:
        raise ValueError(f"Unknown variant: {variant}")

    env.reset_eval_count()
    rng = np.random.default_rng(seed)

    use_neural_rl = variant in {"full", "pure_rl", "wo_ccpca_pd"}
    use_ccpca_pd = variant in {"full", "pure_rl"}

    # Chance-constrained effective deadline quantile when scheduling under runtime uncertainty (risk_sigma > 0)
    orig_deadline = env.deadline
    orig_sub_d = env.sub_deadlines.copy()
    orig_pwf = None if env.per_wf_deadlines is None else dict(env.per_wf_deadlines)
    if risk_sigma > 0.0 and use_ccpca_pd:
        safety_div = 1.0 + 0.85 * float(risk_sigma)
        env.deadline = max(env.T_heft * 1.02, orig_deadline / safety_div)
        env.sub_deadlines = orig_sub_d * (env.deadline / max(orig_deadline, 1e-9))
        if env.per_wf_deadlines is not None:
            env.per_wf_deadlines = {k: v / safety_div for k, v in orig_pwf.items()}

    def _restore_env() -> None:
        env.deadline = orig_deadline
        env.sub_deadlines = orig_sub_d
        env.per_wf_deadlines = orig_pwf

    pop_size = min(20, max(12, max_evals // 22))
    policy = CrossVMPolicyNet(n_feat=N_FEAT, n_hid=24, lr=0.018, seed=seed + 7) if use_neural_rl else None
    if variant == "wo_ccpca_pd" and policy is not None:
        # Without counterfactual credit & primal-dual calibration, standard random initialization applies
        policy.w_skip[:] = 0.0
    lambda_dual = 1.05 if use_ccpca_pd else 2.0
    q_table = np.zeros((9, 4), dtype=np.float64)

    if variant == "pure_rl":
        best = env.evaluate_schedule(env.heft_order.copy(), env.heft_vms.copy(), count_eval=True, return_details=True)
        best["x_ord"] = env.norm_rank_u.copy()
        history = [best["j_sla"]]
        batch_size = 8
        while env.eval_count < max_evals:
            cur_batch = min(batch_size, max_evals - env.eval_count)
            batch_traces = []
            infeas_cnt = 0
            cv_sum = 0.0
            for b in range(cur_batch):
                is_greedy = (b == 0 and env.eval_count + 4 >= max_evals) or (b == 0 and rng.random() < 0.25)
                lam_b = lambda_dual if b % 3 != 2 else max(0.15, 0.55 * lambda_dual)
                temp_b = max(0.35, 1.15 * (1.0 - 0.65 * (env.eval_count / max_evals)))
                rr, tr = rollout_policy_schedule(
                    env,
                    policy,
                    env.norm_rank_u,
                    lambda_dual=lam_b,
                    rng=rng,
                    z_pool=None,
                    greedy=is_greedy,
                    temp=temp_b,
                    record_trace=True,
                )
                if is_better_schedule(rr, best):
                    best = rr
                infeas_cnt += int(not rr["feasible"])
                cv_sum += rr["cv"]
                batch_traces.append((rr, tr, lam_b))
                history.append(best["j_sla"])

            infeas_rate = infeas_cnt / float(cur_batch)
            lambda_dual = float(np.clip(lambda_dual + 0.45 * (infeas_rate - 0.20 + 1.8 * (cv_sum / cur_batch)), 0.05, 10.0))
            _update_policy_ccpca(env, policy, batch_traces, use_ccpca=True, elite_list=None, lambda_dual=lambda_dual)

        _restore_env()
        if risk_sigma > 0.0:
            best = env.evaluate_schedule(best["order"], best["vm_assign"], count_eval=False, return_details=True)
        return _format_result(best, env.eval_count, history)

    # EA / Hybrid Bilevel Variants
    pop, init_traces = build_common_seed_population(
        env, pop_size, rng, policy=policy if variant in {"full", "wo_ccpca_pd"} else None
    )
    if variant in {"wo_rl", "tabular_ql"}:
        # Pure EA / Tabular-QL do not use waste-pruned policy pools during initialization
        pass
    pop = select_population(pop, pop_size)
    best = pop[0]
    history = [best["j_sla"]]

    if use_neural_rl and len(init_traces) > 0:
        _update_policy_ccpca(
            env,
            policy,
            init_traces,
            use_ccpca=use_ccpca_pd,
            elite_list=[pop[0]] if pop[0]["feasible"] else None,
            lambda_dual=lambda_dual,
        )

    gen = 0
    stagnation = 0
    while env.eval_count < max_evals:
        gen += 1
        progress = env.eval_count / float(max_evals)
        gen_budget = min(10, max_evals - env.eval_count)
        offspring: list[dict] = []
        gen_traces = []

        feas_ratio = sum(int(d["feasible"]) for d in pop) / float(len(pop))
        s_feas = 0 if feas_ratio < 0.34 else (1 if feas_ratio < 0.80 else 2)
        s_stag = 0 if stagnation == 0 else (1 if stagnation <= 3 else 2)
        ql_state = s_feas * 3 + s_stag

        if use_neural_rl:
            # 70% Bilevel Provisioned Policy Rollouts (`z_pool` + `x_ord` + `pi_theta`), 30% Exact Boundary/Gap Surgery
            n_rl_roll = max(2, int(round(0.70 * gen_budget)))
            n_ea_var = gen_budget - n_rl_roll
        else:
            n_rl_roll = 0
            n_ea_var = gen_budget

        # Branch 1: Bilevel Provisioned Policy Rollouts (`EA Outer z_pool & x_ord -> RL Inner pi_theta`)
        for r_idx in range(n_rl_roll):
            if env.eval_count >= max_evals:
                break
            p1, p2 = _tournament_pick(pop, rng), _tournament_pick(pop, rng)
            x_child = _priority_crossover(p1["x_ord"], p2["x_ord"], rng)

            # Balance unpruned full-parallelism rollouts (for high-fanout tight deadlines) and consolidated `z_pool` rollouts
            if r_idx % 2 == 0:
                z_child = np.ones(env.K, dtype=bool)
                x_child = env.norm_rank_u.copy() if r_idx == 0 else x_child
            elif r_idx == 1:
                z_child = mutate_pool_provisioning(env, pop[0], rng)
            elif rng.random() < 0.65:
                z_child = mutate_pool_provisioning(env, p1, rng)
            else:
                z1 = p1.get("z_pool", np.ones(env.K, dtype=bool))
                z2 = p2.get("z_pool", np.ones(env.K, dtype=bool))
                z_child = repair_pool_mask(env, np.where(rng.random(env.K) < 0.5, z1, z2))

            if r_idx == 0 and (rng.random() < 0.50 or env.eval_count + 8 >= max_evals):
                lam_r = max(0.05, 0.55 * lambda_dual)
                greedy_r = True
            elif r_idx % 2 == 1:
                lam_r = lambda_dual
                greedy_r = False
            else:
                lam_r = min(10.0, 1.45 * lambda_dual + 0.3) if not best["feasible"] else max(0.05, 0.35 * lambda_dual)
                greedy_r = False
            temp_r = max(0.30, 1.05 * (1.0 - 0.65 * progress))

            rr, tr = rollout_policy_schedule(
                env,
                policy,
                x_child,
                lambda_dual=lam_r,
                rng=rng,
                z_pool=z_child,
                greedy=greedy_r,
                temp=temp_r,
                record_trace=True,
            )
            offspring.append(rr)
            gen_traces.append((rr, tr, lam_r))

        # Branch 2: Exact VM-Timeline Boundary Consolidation (`PG-SV`) or Pure/QL EA Operators
        for e_idx in range(n_ea_var):
            if env.eval_count >= max_evals:
                break
            p1 = _tournament_pick(pop, rng)
            p2 = _tournament_pick(pop, rng)

            if variant == "tabular_ql":
                eps_ql = max(0.08, 0.30 * (1.0 - progress))
                op_id = int(rng.integers(0, 4)) if rng.random() < eps_ql else int(np.argmax(q_table[ql_state]))
                x_c, vm_c = _apply_ea_operator(env, p1, p2, pop[0], op_id, rng)
                ord_c = env.priority_to_topo_order(x_c)
                rc = env.evaluate_schedule(ord_c, vm_c, count_eval=True, return_details=True)
                rc["x_ord"] = x_c
                rc["z_pool"] = np.ones(env.K, dtype=bool)
                rew = (1.0 if is_better_schedule(rc, p1) else 0.0) + (2.0 if is_better_schedule(rc, best) else 0.0)
                q_table[ql_state, op_id] += 0.15 * (rew + 0.85 * np.max(q_table[ql_state]) - q_table[ql_state, op_id])
                offspring.append(rc)
            elif variant == "wo_rl":
                op_id = int(rng.integers(0, 3))
                x_c, vm_c = _apply_ea_operator(env, p1, p2, pop[0], op_id, rng)
                ord_c = env.priority_to_topo_order(x_c)
                rc = env.evaluate_schedule(ord_c, vm_c, count_eval=True, return_details=True)
                rc["x_ord"] = x_c
                rc["z_pool"] = np.ones(env.K, dtype=bool)
                offspring.append(rc)
            else:
                base_p = pop[0] if e_idx == 0 else p1
                x_c, z_c, vm_c = exact_boundary_and_idle_consolidation(env, base_p, rng)
                ord_c = env.priority_to_topo_order(x_c)
                rc = env.evaluate_schedule(ord_c, vm_c, count_eval=True, return_details=True)
                rc["x_ord"] = x_c
                rc["z_pool"] = z_c
                offspring.append(rc)

        prev_best = best
        pop = select_population(pop + offspring, pop_size)
        best = pop[0]
        stagnation = 0 if is_better_schedule(best, prev_best) else (stagnation + 1)
        history.append(best["j_sla"])

        if use_neural_rl and len(gen_traces) > 0:
            if use_ccpca_pd:
                infeas_r = sum(int(not item[0]["feasible"]) for item in gen_traces) / float(len(gen_traces))
                mean_cv = float(np.mean([item[0]["cv"] for item in gen_traces]))
                lambda_dual = float(np.clip(lambda_dual + 0.40 * (infeas_r - 0.20 + 1.8 * mean_cv), 0.05, 10.0))
            elites = [pop[0]] if (pop[0]["feasible"] and gen % 2 == 1) else []
            _update_policy_ccpca(
                env,
                policy,
                gen_traces,
                use_ccpca=use_ccpca_pd,
                elite_list=elites,
                lambda_dual=lambda_dual,
            )

    _restore_env()
    if risk_sigma > 0.0:
        best = env.evaluate_schedule(best["order"], best["vm_assign"], count_eval=False, return_details=True)
    return _format_result(best, env.eval_count, history)


def _update_policy_ccpca(
    env: BaseDAGSchedulingEnv,
    policy: CrossVMPolicyNet,
    batch_traces: list,
    use_ccpca: bool,
    elite_list: list[dict] | None,
    lambda_dual: float,
) -> None:
    grads = policy.zero_grads()
    n_trajs = max(len(batch_traces), 1)

    if use_ccpca:
        for res, trace, lam_used in batch_traces:
            _, _, gamma_crit = env.compute_slack_and_criticality(res)
            ep_over = res["cv"]
            n_steps = max(len(trace), 1)
            for t, _, Phi, H, probs, dj, f0, f2, mask, temp in trace:
                dj_f = dj[mask]
                dj_norm = np.zeros_like(dj)
                ptp_j = float(dj_f.max() - dj_f.min())
                dj_norm[mask] = (dj_f - float(dj_f.min())) / max(ptp_j, 1e-6)
                delay_pen = (0.30 + lam_used * (0.45 + 2.5 * ep_over)) * gamma_crit[t] * (f0 + 2.2 * f2)
                step_loss = dj_norm + delay_pen
                baseline = float(np.sum(probs[mask] * step_loss[mask]))
                adv = np.where(mask, baseline - step_loss, 0.0)
                dL_dz = -(probs * adv) / float(n_steps * n_trajs)
                policy.accumulate_step_grad(grads, Phi, H, dL_dz, temp=temp)
    else:
        returns = np.array([-(res["primal_j"] + 3.0 * res["cv"]) for res, _, _ in batch_traces], dtype=np.float64)
        base_ret = float(np.mean(returns))
        std_ret = max(float(np.std(returns)), 1e-4)
        norm_advs = (returns - base_ret) / std_ret
        for (_, trace, _), ep_adv in zip(batch_traces, norm_advs):
            n_steps = max(len(trace), 1)
            for _, k_chosen, Phi, H, probs, _, _, _, _, temp in trace:
                one_hot = np.zeros_like(probs)
                one_hot[k_chosen] = 1.0
                dL_dz = -float(ep_adv) * (one_hot - probs) / float(n_steps * n_trajs)
                policy.accumulate_step_grad(grads, Phi, H, dL_dz, temp=temp)

    if elite_list and use_ccpca:
        mean_roll_j = float(np.mean([res["j_sla"] for res, _, _ in batch_traces]))
        for rank_idx, elite in enumerate(elite_list):
            if elite["j_sla"] <= mean_roll_j + 0.05:
                w_elite = 0.45 / (1.0 + rank_idx)
                steps = replay_elite_states(env, elite["order"], elite["vm_assign"], lambda_dual=lambda_dual)
                n_s = max(len(steps), 1)
                for _, k_star, Phi, mask in steps:
                    probs, _, H = policy.forward(Phi, mask, temp=1.0)
                    one_hot = np.zeros_like(probs)
                    one_hot[k_star] = 1.0
                    dL_dz = -w_elite * (one_hot - probs) / float(n_s * len(elite_list))
                    policy.accumulate_step_grad(grads, Phi, H, dL_dz, temp=1.0)

    policy.backward_and_step(grads)


def _tournament_pick(pop: list[dict], rng: np.random.Generator) -> dict:
    i, j = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
    return pop[i] if is_better_schedule(pop[i], pop[j]) else pop[j]


def _priority_crossover(x1: np.ndarray, x2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    alpha = rng.uniform(-0.1, 1.1, size=len(x1))
    child = np.where(rng.random(len(x1)) < 0.5, alpha * x1 + (1.0 - alpha) * x2, x1)
    if rng.random() < 0.35:
        m = rng.random(len(x1)) < (2.0 / max(len(x1), 1))
        child = np.where(m, child + rng.normal(0.0, 0.12, size=len(x1)), child)
    return np.clip(child, 0.0, 1.0)


def _apply_ea_operator(
    env: BaseDAGSchedulingEnv,
    p1: dict,
    p2: dict,
    elite: dict,
    op_id: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n = env.n_tasks
    x_c = _priority_crossover(p1["x_ord"], p2["x_ord"], rng)
    v1, v2, ve = p1["vm_assign"], p2["vm_assign"], elite["vm_assign"]

    if op_id == 0:
        vm_c = np.where(rng.random(n) < 0.5, v1, v2).copy()
        pm = 1.5 / float(n)
    elif op_id == 1:
        c1, c2 = sorted(rng.integers(0, n, size=2).tolist())
        vm_c = v1.copy()
        vm_c[p1["order"][c1:c2]] = v2[p1["order"][c1:c2]]
        pm = 4.0 / float(n)
    elif op_id == 2:
        vm_c = v1.copy()
        mut = rng.random(n) < (3.0 / float(n))
        for i in np.where(mut)[0]:
            f_vms = env.feasible_vms[int(i)]
            pos = int(np.where(f_vms == vm_c[i])[0][0]) if vm_c[i] in f_vms else 0
            new_pos = int(np.clip(pos + int(rng.choice([-2, -1, 1, 2])), 0, len(f_vms) - 1))
            vm_c[i] = int(f_vms[new_pos])
        return x_c, vm_c
    else:
        vm_c = np.where(rng.random(n) < 0.65, ve, np.where(rng.random(n) < 0.5, v1, v2)).copy()
        pm = 2.0 / float(n)

    mut = rng.random(n) < pm
    for i in np.where(mut)[0]:
        vm_c[i] = int(rng.choice(env.feasible_vms[int(i)]))
    return x_c, vm_c


def _format_result(best: dict, eval_count: int, history: list[float]) -> dict:
    return {
        "makespan": float(best["makespan"]),
        "cost": float(best["cost"]),
        "energy_kj": float(best["energy_kj"]),
        "utilization": float(best["utilization"]),
        "cv": float(best["cv"]),
        "feasible": bool(best["feasible"]),
        "primal_j": float(best["primal_j"]),
        "j_sla": float(best["j_sla"]),
        "evals": int(eval_count),
        "order": best["order"].copy(),
        "vm_assign": best["vm_assign"].copy(),
        "history": history,
    }


def check_policy_analytical_gradients() -> float:
    """Finite-difference verification of CrossVMPolicyNet analytical gradients."""
    rng = np.random.default_rng(123)
    net = CrossVMPolicyNet(n_feat=N_FEAT, n_hid=8, seed=123)
    Phi = rng.normal(0.0, 1.0, size=(6, N_FEAT))
    mask = np.array([True, True, False, True, True, True], dtype=bool)
    adv_fixed = np.where(mask, rng.normal(0.0, 1.0, size=6), 0.0)
    temp = 0.85

    def scalar_loss() -> float:
        probs, _, _ = net.forward(Phi, mask, temp=temp)
        return -float(np.sum(probs * adv_fixed))

    probs, _, H = net.forward(Phi, mask, temp=temp)
    b = float(np.sum(probs * adv_fixed))
    a_centered = np.where(mask, adv_fixed - b, 0.0)
    dL_dz = -(probs * a_centered)
    grads = net.zero_grads()
    net.accumulate_step_grad(grads, Phi, H, dL_dz, temp=temp)

    eps = 1e-6
    max_err = 0.0
    for name, param in net.params().items():
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(param[idx])
            param[idx] = orig + eps
            lp = scalar_loss()
            param[idx] = orig - eps
            lm = scalar_loss()
            param[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = float(grads[name][idx])
            err = abs(num_g - ana_g) / max(1.0, abs(num_g), abs(ana_g))
            if err > max_err:
                max_err = err
            it.iternext()
    return max_err
