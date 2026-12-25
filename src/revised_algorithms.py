# -*- coding: utf-8 -*-
"""
Audited Final Implementations of SA-DRL Ablations and Baseline Comparators (GATES, HOPS, ACT4JS).

All original files under `src_evorl/` remain 100% read-only and untouched.
This module imports unmodified environment / helper primitives from `src_evorl/` and implements:
  1. `run_gates_gpu_fixed` / `evaluate_zeroshot_gates_fixed`:
       Fixes the GATES task-descriptor zeroing bug (Section 3.1) by passing an explicit
       task descriptor extracted directly from an eligible candidate row (identical across
       all eligible rows, independent of row-0 eligibility and candidate order, bit-for-bit
       identical to original when row 0 is eligible). Does NOT mutate `build_gates_step_ob`
       or any other baseline's observations.
  2. `run_hops_gpu_fixed`:
       Fixes the HOPS strided transition mismatch (Section 3.2) by pairing every sampled
       step `si` (`si < n - 1`) with its true 1-step successor `(ep_s[si + 1], ep_m[si + 1])`
       and marking terminal only at `si == n - 1`. Keeps exact sampling stride, Double DQN
       target, discount 0.95, and terminal penalty timing.
  3. `run_act4js_gpu_fixed`:
       Fixes both ACT4JS issues simultaneously (Section 3.3):
         (a) Computes GAE & returns backward across the COMPLETE `n`-step trajectory first,
             then subsamples at the original `idxs` positions.
         (b) Keeps the greedy candidate (`b == 0` when `is_greedy_batch`) in candidate best
             selection and the 240-evaluation budget, but strictly excludes it from PPO
             advantage standardization, policy loss, and value loss (`greedy_trajs_trained == 0`).
       Preserves exact `ob_rms` collection rule (`raw_batch[0, mask_np]` every `max(1, n // 25)` steps).
  4. `run_pdeac_gpu_ablation`:
       Supports three strictly isolated controlled modes while leaving full SA-DRL (A0) untouched:
         - `"full_telemetry"`: Exact bit-for-bit A0 plus non-invasive telemetry recording
           (elite imitation counts/losses, candidate supplement visits/moves, and reassignment
           queue/population/final-best tracking).
         - `"rand_cand_supplement"`: Control 1 (Section 5) — keeps active-VM boundary and small-queue
           base candidates, computes exact deduplicated slack-supplement count `m`, and draws `m`
           uniform-without-replacement tasks from outside the base set using an independent RNG
           stream `default_rng([seed, call_idx, 918273])`, without disturbing shared `rng` or visit order.
         - `"no_elite_imitation"`: Control 2 (Section 5) — sets `elite_list=None` at both
           initialization update and odd-generation updates so elite imitation loss is strictly 0.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

# Bypass broken optional Anaconda transformers import so real PyG GATConv loads cleanly
sys.modules["transformers"] = None

SRC_EVORL = Path(__file__).resolve().parent
if str(SRC_EVORL) not in sys.path:
    sys.path.insert(0, str(SRC_EVORL))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv  # noqa: F401  (explicit verification import)

from environments import BaseDAGSchedulingEnv
from pd_ceac import (
    N_FEAT,
    replay_elite_states,
    repair_pool_mask,
    mutate_pool_provisioning,
    is_better_schedule,
    select_population,
    _tournament_pick,
    _priority_crossover,
    _format_result,
)
from opensource_baselines import (
    RunningMeanStd,
    compute_centered_ranks,
    build_gates_step_ob,
    StaticDAGGraphCache,
    _hops_stage1_q_ordering,
    get_flat_params,
    norm_init_module,
)
from gpu_algorithms import (
    get_torch_device,
    PDEACPolicyNet,
    _gpu_rollout_pdeac_batch,
    _HOPSPerVMDuelingNet,
    _ACT4JSTokenNet,
    _GATESGpuNet,
    _prepare_gates_gpu_snapshots,
)


def _extract_per_wf_metrics(env: BaseDAGSchedulingEnv, res: dict) -> dict[str, Any]:
    """For multi-workflow environments (DynamicStream_4WFs), record per-workflow makespan and CV."""
    if env.per_wf_deadlines is None:
        return {}
    ft = res["ft"]
    pwf_mk = {}
    pwf_cv = {}
    pwf_ddl = {}
    for wid, d_abs in env.per_wf_deadlines.items():
        mask_w = env.dag.task_wf_id == wid
        c_w = float(np.max(ft[mask_w]))
        cv_w = max(0.0, (c_w - d_abs) / max(d_abs, 1e-9)) if c_w > d_abs + 1e-9 else 0.0
        pwf_mk[str(wid)] = c_w
        pwf_cv[str(wid)] = cv_w
        pwf_ddl[str(wid)] = float(d_abs)
    return {
        "per_wf_makespan": pwf_mk,
        "per_wf_cv": pwf_cv,
        "per_wf_deadlines": pwf_ddl,
    }


def _pack_full_result(
    env: BaseDAGSchedulingEnv,
    best: dict,
    evals: int,
    history: list[float],
    wall_sec: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack complete metrics including order, vm_assign, full convergence trace and eval indices."""
    out = _format_result(best, evals, history)
    # Also compute decimated 48-point history matching run_formal_30seeds.py AND keep full eval indices
    n_h = len(history)
    if n_h <= 48:
        dec_idx = list(range(n_h))
    else:
        dec_idx = np.linspace(0, n_h - 1, 48).round().astype(int).tolist()
    out["wall_sec"] = round(float(wall_sec), 4)
    out["history_full"] = [round(float(x), 6) for x in history]
    out["history"] = [round(float(history[i]), 6) for i in dec_idx]
    out["history_eval_idx"] = [int(i + 1) for i in dec_idx]
    out["order"] = [int(x) for x in best["order"]]
    out["vm_assign"] = [int(x) for x in best["vm_assign"]]
    out.update(_extract_per_wf_metrics(env, best))
    if extra:
        out.update(extra)
    return out


# ==============================================================================
# 1. Fixed GATES (Section 3.1): Explicit Task Descriptor Independent of Row 0
# ==============================================================================

def _gates_forward_step_with_task_vec(
    net: _GATESGpuNet,
    ob_gpu: torch.Tensor,
    ready_task: torch.Tensor,
    dag_mean_s: torch.Tensor,
    dag_ready_s: torch.Tensor,
    tvm_edge_index: torch.Tensor,
) -> torch.Tensor:
    """
    Identical architecture and parameters to `_GATESGpuNet.forward_step`, except `ready_task` (1, 4)
    is passed explicitly instead of hardcoding `ob_gpu[0:1, :4]` (which is zeroed whenever node 0
    is ineligible). Keeps `vm_info = ob_gpu[:, 4:]`, DAG-GAT, Task-VM GAT, and output masking intact.
    """
    vm_info = ob_gpu[:, 4:]
    wf_emb = net.task_feature_enhance(ready_task)
    vm_global = net.transformer_encoder(net.vm_embedding(vm_info.unsqueeze(0))).squeeze(0)

    tvm_in = torch.cat([ready_task, vm_info], dim=0)
    tvm_x = F.elu(net.gat_vm_layer01(tvm_in, tvm_edge_index))
    tvm_x = F.elu(net.gat_vm_layer02(tvm_x, tvm_edge_index))
    tvm_ready = tvm_x[0:1]

    st_emb = torch.cat([wf_emb, dag_mean_s, dag_ready_s, tvm_ready], dim=-1).expand(vm_global.size(0), -1)
    concat_emb = torch.cat([vm_global, st_emb, tvm_x[1:]], dim=-1)
    return net.priority(concat_emb).squeeze(-1)


def extract_gates_ready_task_tensor(ob_norm: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    """
    Extract the normalized 4-D task descriptor from the first eligible candidate row.
    Because `build_gates_step_ob` writes the identical 4 task features to every row before
    zeroing `~mask`, every eligible row carries the exact same normalized task vector,
    independent of node-0 eligibility and candidate ordering, and bit-for-bit identical
    to `ob_norm[0:1, :4]` whenever node 0 is eligible.
    """
    valid_idx = int(np.flatnonzero(mask)[0])
    return torch.from_numpy(ob_norm[valid_idx : valid_idx + 1, :4].copy())


def run_gates_gpu_fixed(
    env: BaseDAGSchedulingEnv,
    max_evals: int = 240,
    seed: int = 42,
    prefer_gpu: bool = True,
    return_model: bool = False,
) -> dict[str, Any]:
    """Fixed per-instance GATES (IJCAI 2025) with eligible-row task descriptor (64-snapshot setting preserved)."""
    t_start = time.perf_counter()
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = get_torch_device(prefer_gpu)

    cpu_dev = torch.device("cpu")
    net_gpu = _GATESGpuNet().to(dev) if dev.type == "cuda" else None
    net = _GATESGpuNet().to(cpu_dev)
    net.eval()
    norm_init_module(net, rng, std=0.5)
    if net_gpu is not None:
        net_gpu.load_state_dict(net.state_dict())
        net_gpu.eval()

    cache = StaticDAGGraphCache(env)
    ob_rms = RunningMeanStd(shape=(8,))
    order = np.argsort(-env.rank_u + 1e-9 * env.dag.release_times, kind="mergesort").astype(np.int32)

    gat_dev = dev if net_gpu is not None else cpu_dev
    snaps_flat, batched_ei, step_to_snap, _ = _prepare_gates_gpu_snapshots(cache, order, gat_dev)
    tvm_ei_cpu = cache.task_vm_edge_index.to(cpu_dev)
    n_snaps = int(step_to_snap[-1]) + 1

    mu_params = get_flat_params(net)
    mu_tensor = torch.tensor(mu_params, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([mu_tensor], lr=0.012)
    sigma = 0.05
    pop_es = min(16, max(10, max_evals // 20))

    best = None
    history: list[float] = []
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol
    n = env.n_tasks
    K = env.K

    def _set_both_params(flat: np.ndarray) -> None:
        offset = 0
        for p in net.parameters():
            numel = p.numel()
            p.data.copy_(torch.from_numpy(flat[offset : offset + numel].reshape(p.shape).astype(np.float32)))
            offset += numel
        if net_gpu is not None:
            net_gpu.gat_dag_layer01.load_state_dict(net.gat_dag_layer01.state_dict())
            net_gpu.gat_dag_layer02.load_state_dict(net.gat_dag_layer02.state_dict())

    def _rollout(flat_p: np.ndarray) -> tuple[dict, np.ndarray]:
        _set_both_params(flat_p)
        vm_avail = np.zeros(K, dtype=np.float64)
        vm_first_st = np.full(K, np.inf, dtype=np.float64)
        vm_last_ft = np.zeros(K, dtype=np.float64)
        vm_busy = np.zeros(K, dtype=np.float64)
        vm_used = np.zeros(K, dtype=bool)
        ft = np.zeros(n, dtype=np.float64)
        vm_assign = np.zeros(n, dtype=np.int32)
        obs_log = []

        with torch.no_grad():
            g_mod = net_gpu if net_gpu is not None else net
            dag_x_g, dag_m_g = g_mod.precompute_episode_dag_gat(snaps_flat, batched_ei, n_snaps, n)
            dag_x_all = dag_x_g.cpu()
            dag_mean_all = dag_m_g.cpu()

            for idx in range(n):
                t = int(order[idx])
                mask = env.allowed_mask[t]
                raw_ob = build_gates_step_ob(
                    env, cache, idx, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign
                )
                if idx % max(1, n // 30) == 0:
                    obs_log.append(raw_ob[mask])
                ob_n = ob_rms.normalize(raw_ob)
                ob_t = torch.from_numpy(ob_n)
                ready_task = extract_gates_ready_task_tensor(ob_n, mask)
                s_id = int(step_to_snap[idx])
                logits = _gates_forward_step_with_task_vec(
                    net,
                    ob_t,
                    ready_task,
                    dag_mean_all[s_id : s_id + 1],
                    dag_x_all[s_id, t : t + 1],
                    tvm_ei_cpu,
                ).numpy()
                k = int(np.argmax(np.where(mask, logits, -1e9)))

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

        res = env.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
        return res, np.vstack(obs_log)

    best_params = mu_params.copy()
    while env.eval_count < max_evals:
        cur_n = min(pop_es + 1, max_evals - env.eval_count)
        eps_list = [np.zeros_like(mu_params)] + [rng.standard_normal(mu_params.shape) for _ in range(cur_n - 1)]
        rewards, gen_obs = [], []
        for eps_v in eps_list:
            cand_p = mu_params + sigma * eps_v
            res, ob_b = _rollout(cand_p)
            if best is None or is_better_schedule(res, best):
                best = res
                best_params = cand_p.copy()
            history.append(best["j_sla"])
            rewards.append(-res["j_sla"])
            gen_obs.append(ob_b)
        ob_rms.update(np.vstack(gen_obs))

        if cur_n >= 3:
            rew_arr = compute_centered_ranks(np.array(rewards, dtype=np.float64))
            eps_mat = np.stack(eps_list, axis=0)
            grad_flat = (-1.0 / (max(cur_n - 1, 1) * sigma)) * np.sum(eps_mat * rew_arr[:, None], axis=0)
            optimizer.zero_grad()
            mu_tensor.grad = torch.from_numpy(grad_flat)
            optimizer.step()
            mu_params = mu_tensor.detach().numpy().copy()
            sigma = max(0.015, sigma * 0.99)

    wall_sec = time.perf_counter() - t_start
    assert env.eval_count == max_evals
    out = _pack_full_result(
        env,
        best,
        env.eval_count,
        history,
        wall_sec,
        extra={"n_snapshots": n_snaps, "device": str(dev)},
    )
    if return_model:
        out["model_bundle"] = {
            "alg": "GATES",
            "model_kind": "gates",
            "flat_params": best_params.copy(),
            "mu_params": mu_params.copy(),
            "rms_mean": ob_rms.mean.copy(),
            "rms_var": ob_rms.var.copy(),
            "rms_count": float(ob_rms.count),
        }
    return out


def evaluate_zeroshot_gates_fixed(
    env_target: BaseDAGSchedulingEnv,
    model_bundle: dict,
    prefer_gpu: bool = True,
) -> dict[str, Any]:
    """Single-pass (`eval_count == 1`) frozen GATES evaluation with fixed task descriptor."""
    t0 = time.perf_counter()
    env_target.reset_eval_count()
    dev = get_torch_device(prefer_gpu)
    assert model_bundle["alg"] == "GATES" and model_bundle["model_kind"] == "gates"

    n = env_target.n_tasks
    K = env_target.K
    cache = StaticDAGGraphCache(env_target)
    ob_rms = RunningMeanStd(shape=(8,))
    ob_rms.mean = model_bundle["rms_mean"].copy()
    ob_rms.var = model_bundle["rms_var"].copy()
    ob_rms.count = float(model_bundle["rms_count"])

    order = np.argsort(-env_target.rank_u + 1e-9 * env_target.dag.release_times, kind="mergesort").astype(np.int32)
    cpu_dev = torch.device("cpu")
    es_net = _GATESGpuNet().to(cpu_dev)
    es_net.eval()
    flat = model_bundle["flat_params"]
    offset = 0
    for p in es_net.parameters():
        numel = p.numel()
        p.data.copy_(torch.from_numpy(flat[offset : offset + numel].reshape(p.shape).astype(np.float32)))
        offset += numel

    es_gpu = _GATESGpuNet().to(dev) if dev.type == "cuda" else es_net
    if es_gpu is not es_net:
        es_gpu.load_state_dict(es_net.state_dict())
        es_gpu.eval()
    snaps_flat, batched_ei, step_to_snap, _ = _prepare_gates_gpu_snapshots(
        cache, order, dev if dev.type == "cuda" else cpu_dev
    )
    tvm_ei_cpu = cache.task_vm_edge_index.to(cpu_dev)
    n_snaps = int(step_to_snap[-1]) + 1
    with torch.no_grad():
        dx_g, dm_g = es_gpu.precompute_episode_dag_gat(snaps_flat, batched_ei, n_snaps, n)
        dag_x_all = dx_g.cpu()
        dag_mean_all = dm_g.cpu()

    vm_avail = np.zeros(K, dtype=np.float64)
    vm_first_st = np.full(K, np.inf, dtype=np.float64)
    vm_last_ft = np.zeros(K, dtype=np.float64)
    vm_busy = np.zeros(K, dtype=np.float64)
    vm_used = np.zeros(K, dtype=bool)
    ft = np.zeros(n, dtype=np.float64)
    vm_assign = np.zeros(n, dtype=np.int32)

    speed = env_target.pool["speed"]
    bw = env_target.pool["bandwidth"]
    lat = env_target.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env_target.dag.pred_ptr, env_target.dag.pred_idx, env_target.dag.pred_vol

    with torch.no_grad():
        for idx in range(n):
            t = int(order[idx])
            mask = env_target.allowed_mask[t]
            raw_ob = build_gates_step_ob(
                env_target, cache, idx, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign
            )
            ob_n = ob_rms.normalize(raw_ob)
            ready_task = extract_gates_ready_task_tensor(ob_n, mask)
            s_id = int(step_to_snap[idx])
            logits = _gates_forward_step_with_task_vec(
                es_net,
                torch.from_numpy(ob_n),
                ready_task,
                dag_mean_all[s_id : s_id + 1],
                dag_x_all[s_id, t : t + 1],
                tvm_ei_cpu,
            ).numpy()
            k = int(np.argmax(np.where(mask, logits, -1e9)))

            ready_k = max(vm_avail[k], env_target.dag.release_times[t])
            p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
            for ptr in range(p0, p1):
                p = int(pred_idx[ptr])
                hp = int(vm_assign[p])
                arr = ft[p]
                if hp != k and pred_vol[ptr] > 0.0:
                    arr += lat[hp, k] + pred_vol[ptr] / bw[hp, k]
                if arr > ready_k:
                    ready_k = arr
            et_k = env_target.dag.runtimes[t] / speed[k]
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

    res = env_target.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
    assert env_target.eval_count == 1
    infer_ms = (time.perf_counter() - t0) * 1000.0
    out = _pack_full_result(
        env_target,
        res,
        env_target.eval_count,
        [res["j_sla"]],
        infer_ms / 1000.0,
        extra={
            "infer_ms": round(float(infer_ms), 3),
            "n_snapshots": n_snaps,
            "device": str(dev),
        },
    )
    return out


# ==============================================================================
# 2. Fixed HOPS (Section 3.2): True 1-Step Transition Target `(s[t], r[t], s[t+1])`
# ==============================================================================

def run_hops_gpu_fixed(
    env: BaseDAGSchedulingEnv,
    max_evals: int = 240,
    seed: int = 42,
    prefer_gpu: bool = True,
    return_model: bool = False,
) -> dict[str, Any]:
    """
    Fixed `HOPS` (ESWA 2024): keeps original sampling stride (`max(1, n // 50)`),
    Double DQN action selection, discount 0.95, and terminal overrun penalty,
    but pairs each retained step `si < n - 1` with its true adjacent next state
    `s[si + 1]` and `mask[si + 1]`, and sets `done = 1.0` strictly at `si == n - 1`.
    """
    t_start = time.perf_counter()
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = get_torch_device(prefer_gpu)

    n = env.n_tasks
    K = env.K
    cache = StaticDAGGraphCache(env)
    ob_rms = RunningMeanStd(shape=(8,))
    order = _hops_stage1_q_ordering(env, rng)

    eval_net = _HOPSPerVMDuelingNet(8, 64).to(dev)
    target_net = _HOPSPerVMDuelingNet(8, 64).to(dev)
    target_net.load_state_dict(eval_net.state_dict())
    roll_net = _HOPSPerVMDuelingNet(8, 64)
    roll_net.load_state_dict({k: v.detach().cpu() for k, v in eval_net.state_dict().items()})
    roll_net.eval()
    optimizer = torch.optim.Adam(eval_net.parameters(), lr=0.003)

    cap = 4000
    buf_s = np.zeros((cap, K, 8), dtype=np.float32)
    buf_m = np.zeros((cap, K), dtype=bool)
    buf_a = np.zeros(cap, dtype=np.int64)
    buf_r = np.zeros(cap, dtype=np.float32)
    buf_ns = np.zeros((cap, K, 8), dtype=np.float32)
    buf_nm = np.ones((cap, K), dtype=bool)
    buf_d = np.zeros(cap, dtype=np.float32)
    ptr_b, size_b, learn_step = 0, 0, 0

    best = None
    history: list[float] = []
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol

    stride = max(1, n // 50)
    idxs = list(range(0, n, stride))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    while env.eval_count < max_evals:
        progress = env.eval_count / float(max_evals)
        eps = 0.0 if (env.eval_count + 4 >= max_evals) else max(0.04, 0.75 * (1.0 - 0.90 * progress))

        vm_avail = np.zeros(K, dtype=np.float64)
        vm_first_st = np.full(K, np.inf, dtype=np.float64)
        vm_last_ft = np.zeros(K, dtype=np.float64)
        vm_busy = np.zeros(K, dtype=np.float64)
        vm_used = np.zeros(K, dtype=bool)
        ft = np.zeros(n, dtype=np.float64)
        vm_assign = np.zeros(n, dtype=np.int32)

        ep_raw_s, ep_s, ep_m, ep_a, ep_r = [], [], [], [], []
        eval_net.eval()
        for idx in range(n):
            t = int(order[idx])
            mask = env.allowed_mask[t]
            raw_ob = build_gates_step_ob(
                env, cache, idx, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign
            )
            if size_b > 0:
                ob_n = ob_rms.normalize(raw_ob)
            else:
                denom = np.maximum(np.max(np.abs(raw_ob), axis=0, keepdims=True), 1.0)
                ob_n = np.clip(raw_ob / denom, -10.0, 10.0).astype(np.float32)
            if rng.random() < eps:
                k = int(rng.choice(env.feasible_vms[t]))
            else:
                with torch.no_grad():
                    st_t = torch.from_numpy(ob_n).unsqueeze(0)
                    mk_t = torch.from_numpy(mask).unsqueeze(0)
                    qv = roll_net(st_t, mk_t).squeeze(0).numpy()
                k = int(np.argmax(qv))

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

            ep_raw_s.append(raw_ob[mask])
            ep_s.append(ob_n)
            ep_m.append(mask)
            ep_a.append(k)
            ep_r.append(-float(raw_ob[k, 5]))

        ob_rms.update(np.vstack(ep_raw_s[:: max(1, n // 30)]))
        res = env.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
        if best is None or is_better_schedule(res, best):
            best = res
        history.append(best["j_sla"])
        ep_r[-1] -= float(env.sla_penalty_weight * res["cv"])

        # Fixed 1-step transition storage: step `si` transitions strictly to `si + 1`!
        for si in idxs:
            is_done = (si == n - 1)
            buf_s[ptr_b] = ep_s[si]
            buf_m[ptr_b] = ep_m[si]
            buf_a[ptr_b] = ep_a[si]
            buf_r[ptr_b] = ep_r[si]
            if not is_done:
                nxt = si + 1
                buf_ns[ptr_b] = ep_s[nxt]
                buf_nm[ptr_b] = ep_m[nxt]
                buf_d[ptr_b] = 0.0
            else:
                buf_ns[ptr_b] = 0.0
                buf_nm[ptr_b] = True
                buf_d[ptr_b] = 1.0
            ptr_b = (ptr_b + 1) % cap
            size_b = min(cap, size_b + 1)

        if size_b >= 96:
            eval_net.train()
            for _ in range(2):
                if learn_step % 40 == 0:
                    target_net.load_state_dict(eval_net.state_dict())
                learn_step += 1
                b_idx = rng.choice(size_b, size=64, replace=False)
                bs = torch.from_numpy(buf_s[b_idx]).to(dev)
                bm = torch.from_numpy(buf_m[b_idx]).to(dev)
                ba = torch.from_numpy(buf_a[b_idx]).unsqueeze(1).to(dev)
                br = torch.from_numpy(buf_r[b_idx]).to(dev)
                bns = torch.from_numpy(buf_ns[b_idx]).to(dev)
                bnm = torch.from_numpy(buf_nm[b_idx]).to(dev)
                bd = torch.from_numpy(buf_d[b_idx]).to(dev)

                q_eval = eval_net(bs, bm).gather(1, ba).squeeze(1)
                with torch.no_grad():
                    next_act = eval_net(bns, bnm).argmax(dim=1, keepdim=True)
                    q_next = target_net(bns, bnm).gather(1, next_act).squeeze(1)
                    q_tgt = br + 0.95 * (1.0 - bd) * q_next
                loss = F.smooth_l1_loss(q_eval, q_tgt)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(eval_net.parameters(), max_norm=1.0)
                optimizer.step()
            roll_net.load_state_dict({k: v.detach().cpu() for k, v in eval_net.state_dict().items()})

    wall_sec = time.perf_counter() - t_start
    assert env.eval_count == max_evals
    out = _pack_full_result(
        env,
        best,
        env.eval_count,
        history,
        wall_sec,
        extra={"hops_stride": stride, "hops_saved_steps": len(idxs), "device": str(dev)},
    )
    if return_model:
        out["model_bundle"] = {
            "alg": "HOPS",
            "state_dict": {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()},
            "rms_mean": ob_rms.mean.copy(),
            "rms_var": ob_rms.var.copy(),
            "rms_count": float(ob_rms.count),
            "seed": int(seed),
        }
    return out


# ==============================================================================
# 3. Fixed ACT4JS (Section 3.3): Full-Trajectory GAE + Exclude Greedy Traj from PPO
# ==============================================================================

def compute_full_trajectory_gae(
    rewards: np.ndarray, values: np.ndarray, gamma: float = 0.95, gae_lam: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact backward GAE and returns over the complete `n`-step sequence (terminal V = 0)."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for ti in range(T - 1, -1, -1):
        nv = 0.0 if ti == T - 1 else float(values[ti + 1])
        delta = float(rewards[ti]) + gamma * nv - float(values[ti])
        gae = delta + gamma * gae_lam * gae
        adv[ti] = gae
    ret = adv + values.astype(np.float32)
    return adv, ret


def run_act4js_gpu_fixed(
    env: BaseDAGSchedulingEnv,
    max_evals: int = 240,
    seed: int = 42,
    prefer_gpu: bool = True,
    return_model: bool = False,
    verify_initial_ratio: bool = False,
) -> dict[str, Any]:
    """
    Fixed `ACT4JS` (`CheWilson/MDPT4JS-HA`):
      1. Computes GAE and returns across the COMPLETE `n`-step sequence before subsampling at `idxs`.
      2. Keeps greedy candidate (`b == 0` when `progress > 0.25 or env.eval_count + B >= max_evals`)
         in candidate best selection and the 240-evaluation budget, while marking and completely
         excluding it from PPO advantage normalization, policy loss, and value loss.
      3. Preserves exact `ob_rms` collection rule (`raw_batch[0, mask_np]` every `max(1, n // 25)` steps).
    """
    t_start = time.perf_counter()
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = get_torch_device(prefer_gpu)

    n = env.n_tasks
    K = env.K
    cache = StaticDAGGraphCache(env)
    ob_rms = RunningMeanStd(shape=(8,))
    order = np.argsort(-env.rank_u + 1e-9 * env.dag.release_times, kind="mergesort").astype(np.int32)

    net = _ACT4JSTokenNet(in_dim=8, d_model=64).to(dev)
    roll_act_net = _ACT4JSTokenNet(in_dim=8, d_model=64)
    roll_act_net.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()})
    roll_act_net.eval()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0025)

    best = None
    history: list[float] = []
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol

    gamma, gae_lam, clip_eps, ent_coef = 0.95, 0.95, 0.20, 0.01
    batch_eps = 10
    has_rms = False

    stride = max(1, n // 60)
    idxs = list(range(0, n, stride))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    greedy_trajs_evaluated = 0
    greedy_trajs_excluded = 0
    greedy_trajs_trained = 0
    sampled_trajs_trained = 0
    max_init_ratio_err = 0.0

    while env.eval_count < max_evals:
        B = min(batch_eps, max_evals - env.eval_count)
        progress = env.eval_count / float(max_evals)
        is_greedy_batch = bool(progress > 0.25 or env.eval_count + B >= max_evals)

        vm_avails = np.zeros((B, K), dtype=np.float64)
        vm_first_sts = np.full((B, K), np.inf, dtype=np.float64)
        vm_last_fts = np.zeros((B, K), dtype=np.float64)
        vm_busys = np.zeros((B, K), dtype=np.float64)
        vm_useds = np.zeros((B, K), dtype=bool)
        fts = np.zeros((B, n), dtype=np.float64)
        vm_assigns = np.zeros((B, n), dtype=np.int32)

        ep_s = [[] for _ in range(B)]
        ep_raw = []
        ep_m = [[] for _ in range(B)]
        ep_a = [[] for _ in range(B)]
        ep_r = [[] for _ in range(B)]
        ep_lp = [[] for _ in range(B)]
        ep_v = [[] for _ in range(B)]

        ob_batch = np.empty((B, K, 8), dtype=np.float32)
        raw_batch = np.empty((B, K, 8), dtype=np.float32)
        m_batch = np.empty((B, K), dtype=bool)

        net.eval()
        with torch.no_grad():
            for idx in range(n):
                t = int(order[idx])
                mask_np = env.allowed_mask[t]
                for b in range(B):
                    rob = build_gates_step_ob(
                        env, cache, idx, t, vm_avails[b], vm_first_sts[b], vm_last_fts[b], vm_busys[b], vm_useds[b], fts[b], vm_assigns[b]
                    )
                    raw_batch[b] = rob
                    if has_rms:
                        ob_batch[b] = ob_rms.normalize(rob)
                    else:
                        denom = np.maximum(np.max(np.abs(rob), axis=0, keepdims=True), 1.0)
                        ob_batch[b] = np.clip(rob / denom, -10.0, 10.0)
                    m_batch[b] = mask_np

                st_t = torch.from_numpy(ob_batch)
                mk_t = torch.from_numpy(m_batch)
                dist, vals = roll_act_net(st_t, mk_t)
                sampled_acts = dist.sample()
                if is_greedy_batch:
                    sampled_acts[0] = torch.argmax(dist.probs[0])
                lps = dist.log_prob(sampled_acts).numpy()
                acts_np = sampled_acts.numpy()
                vals_np = vals.numpy()

                # Preserved original observation statistics collection rule (b=0, every max(1, n // 25) steps)
                if idx % max(1, n // 25) == 0:
                    ep_raw.append(raw_batch[0, mask_np].copy())

                for b in range(B):
                    k = int(acts_np[b])
                    ready_k = max(vm_avails[b, k], env.dag.release_times[t])
                    p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
                    for ptr in range(p0, p1):
                        p = int(pred_idx[ptr])
                        hp = int(vm_assigns[b, p])
                        arr = fts[b, p]
                        if hp != k and pred_vol[ptr] > 0.0:
                            arr += lat[hp, k] + pred_vol[ptr] / bw[hp, k]
                        if arr > ready_k:
                            ready_k = arr
                    et_k = env.dag.runtimes[t] / speed[k]
                    ft_k = ready_k + et_k
                    vm_assigns[b, t] = k
                    fts[b, t] = ft_k
                    vm_avails[b, k] = ft_k
                    vm_busys[b, k] += et_k
                    if not vm_useds[b, k] or ready_k < vm_first_sts[b, k]:
                        vm_first_sts[b, k] = ready_k
                    if not vm_useds[b, k] or ft_k >= vm_last_fts[b, k]:
                        vm_last_fts[b, k] = ft_k
                    vm_useds[b, k] = True

                    ep_s[b].append(ob_batch[b].copy())
                    ep_m[b].append(mask_np)
                    ep_a[b].append(k)
                    ep_r[b].append(-float(raw_batch[b, k, 5]))
                    ep_lp[b].append(float(lps[b]))
                    ep_v[b].append(float(vals_np[b]))

        ob_rms.update(np.vstack(ep_raw))
        has_rms = True

        buf_s, buf_m, buf_a, buf_old_lp, buf_adv, buf_ret = [], [], [], [], [], []
        for b in range(B):
            res = env.evaluate_schedule(order, vm_assigns[b], count_eval=True, return_details=True)
            if best is None or is_better_schedule(res, best):
                best = res
            history.append(best["j_sla"])

            is_greedy_traj = (b == 0 and is_greedy_batch)
            if is_greedy_traj:
                greedy_trajs_evaluated += 1
                greedy_trajs_excluded += 1
                continue

            sampled_trajs_trained += 1
            ep_r[b][-1] -= float(env.sla_penalty_weight * res["cv"])
            full_r = np.asarray(ep_r[b], dtype=np.float32)
            full_v = np.asarray(ep_v[b], dtype=np.float32)
            adv_full, ret_full = compute_full_trajectory_gae(full_r, full_v, gamma=gamma, gae_lam=gae_lam)

            for si in idxs:
                buf_s.append(ep_s[b][si])
                buf_m.append(ep_m[b][si])
                buf_a.append(ep_a[b][si])
                buf_old_lp.append(ep_lp[b][si])
                buf_adv.append(float(adv_full[si]))
                buf_ret.append(float(ret_full[si]))

        if len(buf_a) == 0:
            continue

        adv_all = np.array(buf_adv, dtype=np.float32)
        adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)

        S_ten = torch.from_numpy(np.stack(buf_s)).to(dev)
        M_ten = torch.from_numpy(np.stack(buf_m)).to(dev)
        A_ten = torch.tensor(buf_a, dtype=torch.long, device=dev)
        OLD_ten = torch.tensor(buf_old_lp, dtype=torch.float32, device=dev)
        ADV_ten = torch.from_numpy(adv_all).to(dev)
        RET_ten = torch.tensor(buf_ret, dtype=torch.float32, device=dev)

        if verify_initial_ratio:
            net.eval()
            with torch.no_grad():
                d0, _ = net(S_ten, M_ten)
                r0 = torch.exp(d0.log_prob(A_ten) - OLD_ten)
                err0 = float((r0 - 1.0).abs().max().item())
                if err0 > max_init_ratio_err:
                    max_init_ratio_err = err0

        net.train()
        T_tot = len(buf_a)
        mb_sz = 64
        for _ in range(4):
            perm = torch.randperm(T_tot, device=dev)
            for st_i in range(0, T_tot, mb_sz):
                mb = perm[st_i : st_i + mb_sz]
                dist, val = net(S_ten[mb], M_ten[mb])
                lp = dist.log_prob(A_ten[mb])
                ratio = torch.exp(lp - OLD_ten[mb])
                s1 = ratio * ADV_ten[mb]
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * ADV_ten[mb]
                loss = -torch.min(s1, s2).mean() - ent_coef * dist.entropy().mean() + 0.5 * F.smooth_l1_loss(val, RET_ten[mb])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=0.5)
                optimizer.step()
        roll_act_net.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()})

    wall_sec = time.perf_counter() - t_start
    assert env.eval_count == max_evals
    assert greedy_trajs_trained == 0
    extra = {
        "act4js_stride": stride,
        "act4js_saved_steps": len(idxs),
        "greedy_trajs_evaluated": greedy_trajs_evaluated,
        "greedy_trajs_excluded": greedy_trajs_excluded,
        "greedy_trajs_trained": greedy_trajs_trained,
        "sampled_trajs_trained": sampled_trajs_trained,
        "ob_rms_source": "trajectory_0_every_max(1,n//25)_unchanged",
        "device": str(dev),
    }
    if verify_initial_ratio:
        extra["max_init_ratio_err"] = max_init_ratio_err
    out = _pack_full_result(env, best, env.eval_count, history, wall_sec, extra=extra)
    if return_model:
        out["model_bundle"] = {
            "alg": "ACT4JS",
            "state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            "rms_mean": ob_rms.mean.copy(),
            "rms_var": ob_rms.var.copy(),
            "rms_count": float(ob_rms.count),
        }
    return out


# ==============================================================================
# 4. Controlled SA-DRL Ablations (Section 5 & Section 6 Telemetry)
# ==============================================================================

def _consolidation_with_mode(
    env: BaseDAGSchedulingEnv,
    parent: dict,
    rng: np.random.Generator,
    mode: str,
    seed: int,
    call_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Exact consolidation operator matching `pd_ceac.exact_boundary_and_idle_consolidation` line-for-line,
    extended with:
      - `mode == "full_telemetry"`: identical behavior to original A0, plus telemetry dict.
      - `mode == "rand_cand_supplement"`: replaces ONLY the deduplicated slack-supplement tasks
        (count `m`) with `m` uniform-without-replacement tasks from outside the base candidate set,
        drawn from an independent RNG stream `default_rng([seed, call_idx, 918273])`.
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

    info: dict[str, Any] = {
        "parent_feasible": bool(parent["feasible"]),
        "n_base_cands": 0,
        "m_supplement": 0,
        "n_supp_visited": 0,
        "n_supp_moved": 0,
        "n_moves": 0,
        "proposed_slots": {},
        "parent_lft": lft,
    }

    if not parent["feasible"]:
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
        return x_ord, repair_pool_mask(env, z_pool), vm_new, info

    vm_intervals: list[list[tuple[float, float]]] = [[] for _ in range(K)]
    for u in parent["order"]:
        u_int = int(u)
        vm_intervals[int(vm_new[u_int])].append((float(st[u_int]), float(ft[u_int])))

    vm_used = parent["vm_used"]
    lease_span = parent["lease_span"]
    vm_first_st = parent["vm_first_st"]
    vm_last_ft = parent["vm_last_ft"]

    # Base candidates: boundary tasks + small-queue (<= 3) tasks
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

    n_base = len(cand_tasks)
    base_set = set(cand_tasks)

    # Compute exact deduplicated supplement list under original rule to obtain `m`
    slack_cands = np.argsort(-(tf * (price[vm_new] + 0.002)))
    orig_supp: list[int] = []
    for u in slack_cands[:10]:
        u_int = int(u)
        if tf[u_int] > 1e-4 and u_int not in base_set:
            orig_supp.append(u_int)
    m = len(orig_supp)

    if mode == "rand_cand_supplement":
        if m > 0:
            outside_base = [u for u in range(n) if u not in base_set]
            supp_rng = np.random.default_rng([int(seed), int(call_idx), 918273])
            k_draw = min(m, len(outside_base))
            drawn = [int(x) for x in supp_rng.choice(outside_base, size=k_draw, replace=False)]
            supp_tasks = drawn
        else:
            supp_tasks = []
    else:
        supp_tasks = orig_supp

    cand_tasks.extend(supp_tasks)
    supp_set = set(supp_tasks)
    info["n_base_cands"] = n_base
    info["m_supplement"] = len(supp_tasks)

    if len(cand_tasks) == 0:
        return x_ord, z_pool, vm_new, info

    # Preserve exact original rng call and shared candidate order
    rng.shuffle(cand_tasks[: min(len(cand_tasks), 8)])
    edits_done = 0
    max_surgical = 3

    for t in cand_tasks:
        if edits_done >= max_surgical:
            break
        if t in supp_set:
            info["n_supp_visited"] += 1
        cur_k = int(vm_new[t])
        p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
        s0, s1 = int(succ_ptr[t]), int(succ_ptr[t + 1])

        cur_savings = price[cur_k] * (env.dag.runtimes[t] / speed[cur_k])
        if t == int(parent["vm_first_task"][cur_k]) or t == int(parent["vm_last_task"][cur_k]):
            cur_savings *= 1.8

        best_h = cur_k
        best_net_gain = 1e-6
        best_slot: tuple[float, float] | None = None

        for h_raw in env.feasible_vms[t]:
            h = int(h_raw)
            if h == cur_k or not vm_used[h]:
                continue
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

            ivs = vm_intervals[h]
            placed_st = -1.0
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
            info["proposed_slots"][t] = best_slot
            if t in supp_set:
                info["n_supp_moved"] += 1

    info["n_moves"] = edits_done
    if edits_done == 0 and rng.random() < 0.5:
        m_idx = rng.choice(n, size=max(1, min(5, n // 20)), replace=False)
        x_ord[m_idx] = np.clip(x_ord[m_idx] + rng.normal(0.0, 0.12, size=len(m_idx)), 0.0, 1.0)

    return x_ord, repair_pool_mask(env, vm_used | (np.bincount(vm_new, minlength=K) > 0)), vm_new, info


def _gpu_update_pdeac_instrumented(
    env: BaseDAGSchedulingEnv,
    policy: PDEACPolicyNet,
    optimizer: torch.optim.Optimizer,
    dev: torch.device,
    batch_traces: list[tuple[dict, list, float]],
    elite_list: list[dict] | None,
    lambda_dual: float,
    n_epochs: int = 3,
) -> dict[str, Any]:
    """Exact `_gpu_update_pdeac` (`use_slack_credit=True`) returning elite sample count and loss telemetry."""
    policy.train()
    stride = 1 if env.n_tasks <= 250 else max(1, env.n_tasks // 200)

    phi_list, mask_list, loss_vec_list = [], [], []
    for res, trace, lam_used in batch_traces:
        _, _, gamma_crit = env.compute_slack_and_criticality(res)
        ep_over = res["cv"]
        for t, _, Phi, dj, f0, f2, mask in trace[::stride]:
            dj_f = dj[mask]
            dj_norm = np.zeros_like(dj, dtype=np.float32)
            ptp_j = float(dj_f.max() - dj_f.min())
            dj_norm[mask] = (dj_f - float(dj_f.min())) / max(ptp_j, 1e-6)
            delay_pen = (0.30 + lam_used * (0.45 + 2.5 * ep_over)) * gamma_crit[t] * (f0 + 2.2 * f2)
            step_loss = (dj_norm + delay_pen).astype(np.float32)
            phi_list.append(Phi.astype(np.float32))
            mask_list.append(mask)
            loss_vec_list.append(step_loss)

    Phi_t = torch.from_numpy(np.stack(phi_list)).to(dev)
    Mask_t = torch.from_numpy(np.stack(mask_list)).to(dev)
    Loss_t = torch.from_numpy(np.stack(loss_vec_list)).to(dev)

    has_elite = False
    n_elite_samples = 0
    if elite_list:
        mean_roll_j = float(np.mean([r["j_sla"] for r, _, _ in batch_traces]))
        e_phis, e_masks, e_acts, e_weights = [], [], [], []
        for r_idx, elite in enumerate(elite_list):
            if elite["j_sla"] <= mean_roll_j + 0.05:
                w_e = 0.35 / (1.0 + r_idx)
                steps = replay_elite_states(env, elite["order"], elite["vm_assign"], lambda_dual=lambda_dual)
                for _, k_star, Phi_e, m_e in steps[::stride]:
                    e_phis.append(Phi_e.astype(np.float32))
                    e_masks.append(m_e)
                    e_acts.append(k_star)
                    e_weights.append(w_e)
        if len(e_phis) > 0:
            has_elite = True
            n_elite_samples = len(e_phis)
            E_Phi = torch.from_numpy(np.stack(e_phis)).to(dev)
            E_Mask = torch.from_numpy(np.stack(e_masks)).to(dev)
            E_Act = torch.tensor(e_acts, dtype=torch.long, device=dev)
            E_W = torch.tensor(e_weights, dtype=torch.float32, device=dev)

    elite_losses: list[float] = []
    for _ in range(n_epochs):
        probs = policy(Phi_t, Mask_t, temp=1.0)
        with torch.no_grad():
            baseline = (probs * Loss_t).sum(dim=-1, keepdim=True)
            adv = torch.where(Mask_t, baseline - Loss_t, torch.zeros_like(Loss_t))
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean()
        loss = -(probs * adv).sum(dim=-1).mean() - 0.005 * ent

        if has_elite:
            e_probs = policy(E_Phi, E_Mask, temp=1.0)
            chosen_p = e_probs.gather(1, E_Act.unsqueeze(1)).squeeze(1).clamp_min(1e-12)
            el_pos = (E_W * torch.log(chosen_p)).mean()
            elite_losses.append(float(-el_pos.detach().item()))
            loss = loss - el_pos
        else:
            elite_losses.append(0.0)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.5)
        optimizer.step()

    return {
        "elite_triggered": bool(has_elite),
        "elite_samples": int(n_elite_samples),
        "elite_loss_mean": float(np.mean(elite_losses)),
    }


def run_pdeac_gpu_ablation(
    env: BaseDAGSchedulingEnv,
    max_evals: int = 240,
    seed: int = 42,
    ablation_mode: str = "full_telemetry",
    prefer_gpu: bool = True,
) -> dict[str, Any]:
    """
    Run controlled SA-DRL ablations with exact 172 policy + 68 local-modification budget split:
      - `"full_telemetry"`:       Exact A0 (bit-for-bit identical to archived PD-EAC) + telemetry.
      - `"rand_cand_supplement"`: Control 1 (replace slack-priority supplement with random `m` tasks).
      - `"no_elite_imitation"`:   Control 2 (disable elite imitation loss in init & odd-gen updates).
    """
    if ablation_mode not in {"full_telemetry", "rand_cand_supplement", "no_elite_imitation"}:
        raise ValueError(f"Unknown ablation_mode: {ablation_mode}")

    t_start = time.perf_counter()
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = get_torch_device(prefer_gpu)

    n = env.n_tasks
    K = env.K
    pop_size = min(20, max(12, max_evals // 24))
    policy = PDEACPolicyNet(n_feat=N_FEAT, d_model=32, nhead=2).to(dev)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.008, weight_decay=1e-4)
    lambda_dual = 1.10

    disable_elite = (ablation_mode == "no_elite_imitation")
    cons_mode = "rand_cand_supplement" if ablation_mode == "rand_cand_supplement" else "full_telemetry"

    # Telemetry accumulators
    n_policy_evals = 0
    n_local_evals = 0
    elite_update_logs: list[dict[str, Any]] = []
    local_child_records: list[dict[str, Any]] = []
    call_idx = 0

    # Cold-start initialization (12 policy rollouts)
    pop: list[dict] = []
    history: list[float] = []
    init_n = min(pop_size, max_evals)
    lam_grid = np.linspace(0.25, 3.5, init_n)
    init_specs = [(rng.random(n), np.ones(K, dtype=bool), float(lam_grid[i]), i == 0, 1.0) for i in range(init_n)]
    init_out = _gpu_rollout_pdeac_batch(env, policy, dev, init_specs, rng, record_traces=True)
    n_policy_evals += len(init_out)
    for rr, _, _ in init_out:
        rr["_src_tag"] = "init_policy"
        pop.append(rr)
    pop = select_population(pop, pop_size)
    best = pop[0]
    history.extend([best["j_sla"]] * len(init_out))

    init_elites = None if disable_elite else ([pop[0]] if pop[0]["feasible"] else None)
    u_info = _gpu_update_pdeac_instrumented(env, policy, optimizer, dev, init_out, init_elites, lambda_dual)
    u_info["gen"] = 0
    u_info["eligible_slot"] = bool(pop[0]["feasible"])
    elite_update_logs.append(u_info)

    gen = 0
    stagnation = 0
    while env.eval_count < max_evals:
        gen += 1
        progress = env.eval_count / float(max_evals)
        gen_budget = min(10, max_evals - env.eval_count)
        offspring: list[dict] = []

        n_rl_roll = max(2, int(round(0.70 * gen_budget))) if gen_budget >= 3 else gen_budget
        n_ea_var = gen_budget - n_rl_roll

        gen_traces = []
        if n_rl_roll > 0:
            specs = []
            for r_idx in range(n_rl_roll):
                p1, p2 = _tournament_pick(pop, rng), _tournament_pick(pop, rng)
                x_child = _priority_crossover(p1["x_ord"], p2["x_ord"], rng)
                if r_idx % 2 == 0:
                    z_child = np.ones(K, dtype=bool)
                    if r_idx == 0:
                        x_child = env.norm_rank_u.copy()
                elif r_idx == 1 and best["feasible"]:
                    z_child = mutate_pool_provisioning(env, pop[0], rng)
                elif p1["feasible"] and rng.random() < 0.65:
                    z_child = mutate_pool_provisioning(env, p1, rng)
                else:
                    z1 = p1.get("z_pool", np.ones(K, dtype=bool))
                    z2 = p2.get("z_pool", np.ones(K, dtype=bool))
                    z_child = repair_pool_mask(env, np.where(rng.random(K) < 0.5, z1, z2))

                if r_idx == 0 and (progress > 0.15 or env.eval_count + gen_budget >= max_evals):
                    lam_r = max(0.08, 0.70 * lambda_dual) if best["feasible"] else lambda_dual
                    greedy_r = True
                elif r_idx == 1 and progress > 0.50 and best["feasible"]:
                    lam_r = max(0.08, 0.65 * lambda_dual)
                    greedy_r = True
                elif r_idx % 2 == 1:
                    lam_r = lambda_dual
                    greedy_r = False
                else:
                    lam_r = min(12.0, 1.50 * lambda_dual + 0.4) if not best["feasible"] else max(0.05, 0.40 * lambda_dual)
                    greedy_r = False
                temp_r = max(0.28, 1.05 * (1.0 - 0.65 * progress))
                specs.append((x_child, z_child, lam_r, greedy_r, temp_r))

            gen_traces = _gpu_rollout_pdeac_batch(env, policy, dev, specs, rng, record_traces=True)
            n_policy_evals += len(gen_traces)
            for rr, _, _ in gen_traces:
                rr["_src_tag"] = f"gen{gen}_policy"
                offspring.append(rr)

        gen_local_objs: list[tuple[dict, dict]] = []
        for e_idx in range(n_ea_var):
            if env.eval_count >= max_evals:
                break
            p1, p2 = _tournament_pick(pop, rng), _tournament_pick(pop, rng)
            base_p = pop[0] if e_idx == 0 else p1
            call_idx += 1
            x_c, z_c, vm_c, c_info = _consolidation_with_mode(env, base_p, rng, cons_mode, seed, call_idx)
            ord_c = env.priority_to_topo_order(x_c)
            rc = env.evaluate_schedule(ord_c, vm_c, count_eval=True, return_details=True)
            n_local_evals += 1
            rc["x_ord"] = x_c
            rc["z_pool"] = z_c
            tag = f"local_{call_idx}"
            rc["_src_tag"] = tag
            offspring.append(rc)

            # Non-invasive Section 5 & Section 6 record (does not affect RNG or selection)
            slots = c_info["proposed_slots"]
            if slots:
                ref_lft = c_info["parent_lft"]
                max_gap = max(abs(s[0] - float(rc["st"][t])) for t, s in slots.items())
                max_bound_exc = max(float(rc["ft"][t]) - float(ref_lft[t]) for t in slots)
                diff_slot = bool(max_gap > 1e-6)
                exceeds_bound = bool(max_bound_exc > 1e-6)
                late_child = bool(not rc["feasible"])
                feas_j_imp = bool(rc["feasible"] and rc["primal_j"] < base_p["primal_j"] - 1e-9)
            else:
                max_gap = 0.0
                diff_slot = False
                exceeds_bound = False
                late_child = bool(not rc["feasible"])
                feas_j_imp = bool(c_info["parent_feasible"] and rc["feasible"] and rc["primal_j"] < base_p["primal_j"] - 1e-9)

            rec = {
                "call_idx": call_idx,
                "gen": gen,
                "eval": int(env.eval_count),
                "tag": tag,
                "parent_feasible": c_info["parent_feasible"],
                "n_base_cands": c_info["n_base_cands"],
                "m_supplement": c_info["m_supplement"],
                "n_supp_visited": c_info["n_supp_visited"],
                "n_supp_moved": c_info["n_supp_moved"],
                "n_moves": c_info["n_moves"],
                "max_gap_s": round(float(max_gap), 6),
                "slot_differs": diff_slot,
                "exceeds_old_bound": exceeds_bound,
                "late_after_rebuild": late_child,
                "feasible_and_J_improved": feas_j_imp,
                "entered_pop": False,
                "became_gen_best": False,
                "became_final_best": False,
            }
            local_child_records.append(rec)
            gen_local_objs.append((rc, rec))

        prev_best = best
        pop = select_population(pop + offspring, pop_size)
        best = pop[0]
        pop_ids = {id(ind) for ind in pop}
        best_id = id(best)
        for rc_obj, rec in gen_local_objs:
            if id(rc_obj) in pop_ids:
                rec["entered_pop"] = True
            if id(rc_obj) == best_id:
                rec["became_gen_best"] = True

        stagnation = 0 if is_better_schedule(best, prev_best) else (stagnation + 1)
        history.extend([best["j_sla"]] * len(offspring))

        if len(gen_traces) > 0:
            infeas_r = sum(int(not item[0]["feasible"]) for item in gen_traces) / float(len(gen_traces))
            mean_cv = float(np.mean([item[0]["cv"] for item in gen_traces]))
            lambda_dual = float(np.clip(lambda_dual + 0.42 * (infeas_r - 0.20 + 1.8 * mean_cv), 0.05, 12.0))
            elites = None if disable_elite else ([pop[0]] if (pop[0]["feasible"] and gen % 2 == 1) else None)
            u_info = _gpu_update_pdeac_instrumented(env, policy, optimizer, dev, gen_traces, elites, lambda_dual)
            u_info["gen"] = gen
            u_info["eligible_slot"] = bool(pop[0]["feasible"] and gen % 2 == 1)
            elite_update_logs.append(u_info)

    # Mark final winner tag if it came from a local reassignment step
    final_tag = best.get("_src_tag", "")
    for rec in local_child_records:
        if rec["tag"] == final_tag:
            rec["became_final_best"] = True

    wall_sec = time.perf_counter() - t_start
    assert env.eval_count == max_evals
    if max_evals == 240:
        assert n_policy_evals == 172 and n_local_evals == 68, (n_policy_evals, n_local_evals)

    # Summarize telemetry compactly
    feas_calls = [r for r in local_child_records if r["parent_feasible"]]
    moved_calls = [r for r in feas_calls if r["n_moves"] > 0]
    supp_pos_calls = [r for r in feas_calls if r["m_supplement"] > 0]
    supp_visited_calls = [r for r in supp_pos_calls if r["n_supp_visited"] > 0]
    supp_moved_calls = [r for r in supp_pos_calls if r["n_supp_moved"] > 0]
    supp_entered_pop = [r for r in supp_moved_calls if r["entered_pop"]]
    supp_final_best = [r for r in supp_moved_calls if r["became_final_best"]]

    telemetry = {
        "ablation_mode": ablation_mode,
        "n_policy_evals": n_policy_evals,
        "n_local_evals": n_local_evals,
        "device": str(dev),
        "elite": {
            "total_updates": len(elite_update_logs),
            "eligible_slots": sum(int(u["eligible_slot"]) for u in elite_update_logs),
            "triggered_updates": sum(int(u["elite_triggered"]) for u in elite_update_logs),
            "total_elite_samples": sum(int(u["elite_samples"]) for u in elite_update_logs),
            "mean_elite_loss_all_updates": float(np.mean([u["elite_loss_mean"] for u in elite_update_logs])),
            "mean_elite_loss_when_triggered": (
                float(np.mean([u["elite_loss_mean"] for u in elite_update_logs if u["elite_triggered"]]))
                if any(u["elite_triggered"] for u in elite_update_logs)
                else 0.0
            ),
            "per_update": elite_update_logs,
        },
        "consolidation": {
            "total_local_calls": len(local_child_records),
            "feasible_parent_calls": len(feas_calls),
            "infeasible_parent_calls": len(local_child_records) - len(feas_calls),
            "calls_with_moves": len(moved_calls),
            "slot_differs_gt_1us": sum(int(r["slot_differs"]) for r in moved_calls),
            "exceeds_old_bound_gt_1us": sum(int(r["exceeds_old_bound"]) for r in moved_calls),
            "late_after_rebuild": sum(int(r["late_after_rebuild"]) for r in moved_calls),
            "feasible_and_J_improved": sum(int(r["feasible_and_J_improved"]) for r in moved_calls),
            "moved_entered_pop": sum(int(r["entered_pop"]) for r in moved_calls),
            "moved_became_gen_best": sum(int(r["became_gen_best"]) for r in moved_calls),
            "moved_became_final_best": sum(int(r["became_final_best"]) for r in moved_calls),
            "supp_calls_m_gt_0": len(supp_pos_calls),
            "supp_total_m": sum(int(r["m_supplement"]) for r in feas_calls),
            "supp_calls_visited": len(supp_visited_calls),
            "supp_total_visited": sum(int(r["n_supp_visited"]) for r in feas_calls),
            "supp_calls_moved": len(supp_moved_calls),
            "supp_total_moved": sum(int(r["n_supp_moved"]) for r in feas_calls),
            "supp_moved_entered_pop": len(supp_entered_pop),
            "supp_moved_became_final_best": len(supp_final_best),
        },
        "final_best_source_tag": final_tag,
    }
    if disable_elite:
        assert telemetry["elite"]["total_elite_samples"] == 0
        assert telemetry["elite"]["mean_elite_loss_all_updates"] == 0.0

    return _pack_full_result(env, best, env.eval_count, history, wall_sec, extra={"telemetry": telemetry})
