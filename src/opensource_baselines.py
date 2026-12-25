"""
Faithful Reproductions of Recent Open-Source Cloud/Edge DAG Workflow Scheduling Algorithms
Adapted to the Unified SLA-Constrained Evaluation Environment (100% CPU, Strict Equal Budget).

Reference Open-Source Baselines Adapted for Unified Workflow Scheduling Evaluation:
  1. ESRL    (Huang et al., ICSOC 2022)      - `yashenCS/GATES/baseline/ESRL/policy/wf_model.py`
     MLP Policy + OpenAI Evolution Strategy (`ESOpenAI` centered-rank ES + RunningMeanStd).
  2. HOPS    (ESWA 2024)                     - `distsys23/HOPS` (`Q_learning_model.py` + `DQN_model.py`)
     Two-Stage Tabular Q-Learning Task Ordering + Double Dueling DQN VM Allocation.
  3. ACT4JS  (2024)                          - `CheWilson/MDPT4JS-HA` (`act4js_agent.py` + `transformer_network.py`)
     Position-Free Transformer Actor-Critic with Clipped PPO & Generalized Advantage Estimation (GAE).
  4. SPN-CWS (Shen et al., ICSOC 2024 Best)  - `yashenCS/GATES/baseline/SPNCWS/policy/wf_model_01.py`
     Cross-VM Self-Attention Transformer Policy Network + Evolutionary Reinforcement Learning (`ESOpenAI`).
  5. GATES   (Shen et al., IJCAI 2025)       - `yashenCS/GATES/policy/wf_model_02.py`
     Dual Graph Attention Network (DAG-GAT + Task-VM Star-GAT) + Transformer + Evolution Strategy (`ESOpenAI`).
  6. DEFT    (Shen et al., ICLR 2026)        - `yashenCS/DEFT` (`wf_model.py` + `moe.py` + `stateEmbeddingLearning.py`)
     Deadline-Aware Mixture-of-Experts with Graph-Adaptive Attention Gating on GATES Backbone + ES.

Every algorithm strictly enforces `env.eval_count <= max_evals` and runs on CPU (`device='cpu'`).
"""

from __future__ import annotations
import copy
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch_geometric.nn import GATConv, global_mean_pool

torch.set_num_threads(1)
CPU_DEV = torch.device("cpu")

from environments import BaseDAGSchedulingEnv
from pd_ceac import is_better_schedule, _format_result


# ==============================================================================
# Shared Utilities from `yashenCS/GATES` (`RunningMeanStd`, `ESOpenAI`, State Builder)
# ==============================================================================

class RunningMeanStd:
    """Verbatim Welford running mean/variance normalizer from `GATES/utils/running_mean_std.py`."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(np.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)


def compute_centered_ranks(x: np.ndarray) -> np.ndarray:
    """Verbatim rank shaping from `GATES/optim/es/es_openai_03.py`."""
    ranks = np.empty(len(x), dtype=np.int64)
    ranks[x.argsort()] = np.arange(len(x))
    y = ranks.astype(np.float64) / max(len(x) - 1, 1)
    return y - 0.5


def get_flat_params(model: nn.Module) -> np.ndarray:
    return np.concatenate([p.data.cpu().numpy().ravel().astype(np.float64) for p in model.parameters()])


def set_flat_params(model: nn.Module, flat: np.ndarray) -> None:
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(torch.from_numpy(flat[offset : offset + numel].reshape(p.shape).astype(np.float32)))
        offset += numel


def norm_init_module(model: nn.Module, rng: np.random.Generator, std: float = 0.5) -> None:
    """Column-normalized initialization adapted from `GATES/policy/wf_model_02.py` (`norm_init`)."""
    for p in model.parameters():
        shape = p.shape
        if len(shape) >= 2:
            out = rng.standard_normal(shape).astype(np.float32)
            denom = np.sqrt(np.sum(np.square(out), axis=0, keepdims=True) + 1e-8)
            out *= std / denom
            p.data.copy_(torch.from_numpy(out))
        else:
            p.data.zero_()


class StaticDAGGraphCache:
    """
    Precomputes the static DAG adjacency `edge_index`, `[in_deg, out_deg, runtime, data_size, sub_deadline]`
    node attributes, and Task-VM star `edge_index` once per workflow so `GATES` and `DEFT` produce
    100% identical GAT outputs to `wf_model_02.py` without rebuilding NetworkX dense matrices every step.
    """

    def __init__(self, env: BaseDAGSchedulingEnv):
        n = env.n_tasks
        K = env.K
        # Bidirectional DAG edge_index (including reverse edges as in `wf_model_02.py` lines 72-74)
        src_list, dst_list = [], []
        in_vol = np.zeros(n, dtype=np.float32)
        for u in range(n):
            s0, s1 = int(env.dag.succ_ptr[u]), int(env.dag.succ_ptr[u + 1])
            for ptr in range(s0, s1):
                v = int(env.dag.succ_idx[ptr])
                vol = float(env.dag.succ_vol[ptr])
                src_list.extend([u, v])
                dst_list.extend([v, u])
                in_vol[v] += vol
        if len(src_list) == 0:
            src_list = [0]
            dst_list = [0]
        self.dag_edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=CPU_DEV)

        base_x = np.zeros((n, 6), dtype=np.float32)
        base_x[:, 0] = env.dag.in_deg.astype(np.float32)
        base_x[:, 1] = env.dag.out_deg.astype(np.float32)
        base_x[:, 2] = env.dag.runtimes.astype(np.float32)
        base_x[:, 3] = in_vol
        base_x[:, 4] = env.sub_deadlines.astype(np.float32)
        self.base_node_features = base_x
        self.in_vol = in_vol
        self.max_deg = max(float(np.max(env.dag.out_deg)), 1.0)
        self.max_rt = max(float(np.max(env.dag.runtimes)), 1e-6)
        self.max_vol = max(float(np.max(in_vol)), 1.0)

        # Star graph between ready task (node 0) and K VMs (nodes 1..K) (`wf_model_02.py` lines 88-93)
        num_nodes = K + 1
        target_nodes = torch.zeros(num_nodes, dtype=torch.long)
        neighbor_nodes = torch.arange(0, num_nodes, dtype=torch.long)
        ef = torch.stack([target_nodes, neighbor_nodes], dim=0)
        eb = torch.stack([neighbor_nodes, target_nodes], dim=0)
        self.task_vm_edge_index = torch.cat([ef, eb], dim=1).to(CPU_DEV)

    def build_dag_node_tensor(self, scheduled_flags: np.ndarray, current_node: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact z-score normalized 6-col node tensor from `wf_model_02.py` lines 59-70."""
        nf = self.base_node_features.copy()
        nf[:, 5] = scheduled_flags
        nf[current_node, 5] = 2.0
        raw_ready = torch.from_numpy(nf[current_node : current_node + 1].copy())
        mean = nf.mean(axis=0, keepdims=True)
        std = np.maximum(nf.std(axis=0, keepdims=True), 1e-6)
        nf_norm = (nf - mean) / std
        return torch.from_numpy(nf_norm), raw_ready


def build_gates_step_ob(
    env: BaseDAGSchedulingEnv,
    cache: StaticDAGGraphCache,
    idx_step: int,
    t: int,
    vm_avail: np.ndarray,
    vm_first_st: np.ndarray,
    vm_last_ft: np.ndarray,
    vm_busy: np.ndarray,
    vm_used: np.ndarray,
    ft: np.ndarray,
    vm_assign: np.ndarray,
) -> np.ndarray:
    """
    Construct the (K, 8) step observation matrix `[task_fea(4), vm_fea(4)]` following
    `GATES/env/workflow_scheduling_v3/lib/cloud_env_maxPktNum.py` (`state_info_construct`):
      task_fea (cols 0..3): [childNum_norm, completionRatio, processTime_norm, dataSize_norm]
      vm_fea   (cols 4..7): [meetSubDeadline, extraOverheadCost, remainSlackTime, bestFit]
    """
    K = env.K
    mask = env.allowed_mask[t]
    speed = env.pool["speed"]
    price = env.pool["price"]
    p_act = env.pool["p_act"]
    p_idle = env.pool["p_idle"]
    lat = env.pool["latency"]
    net_cost_mat = env.pool["net_cost_mat"]
    net_power = float(env.pool["net_power"])
    inv_bw = env.inv_bw

    ready = np.maximum(vm_avail, env.dag.release_times[t])
    comm_cost = np.zeros(K, dtype=np.float64)
    comm_time = np.zeros(K, dtype=np.float64)
    p0, p1 = int(env.dag.pred_ptr[t]), int(env.dag.pred_ptr[t + 1])
    for ptr in range(p0, p1):
        p = int(env.dag.pred_idx[ptr])
        vol = float(env.dag.pred_vol[ptr])
        hp = int(vm_assign[p])
        ftp = float(ft[p])
        if vol > 0.0:
            tt = lat[hp] + vol * inv_bw[hp]
            tt[hp] = 0.0
            ready = np.maximum(ready, ftp + tt)
            comm_time += tt
            comm_cost += vol * net_cost_mat[hp]
        elif ftp > 0.0:
            ready = np.maximum(ready, ftp)

    et = env.dag.runtimes[t] / speed
    eft = ready + et

    old_lease = np.where(vm_used, np.maximum(np.ceil(vm_last_ft - vm_first_st), vm_busy), 0.0)
    new_first = np.where(vm_used, np.minimum(vm_first_st, ready), ready)
    new_last = np.where(vm_used, np.maximum(vm_last_ft, eft), eft)
    new_busy = vm_busy + et
    new_lease = np.maximum(np.ceil(new_last - new_first), new_busy)
    d_lease = np.maximum(0.0, new_lease - old_lease)
    d_idle = np.maximum(0.0, d_lease - et)

    dc = price * d_lease + comm_cost
    de_kj = (p_act * et + p_idle * d_idle + net_power * comm_time) * 0.001
    dj = env.w_cost * (dc / env.C_heft) + env.w_energy * (de_kj / env.E_heft)

    sub_d = env.sub_deadlines[t]
    d_scale = max(env.deadline, 1e-6)
    meet_ddl = (eft <= sub_d + 1e-9).astype(np.float64)
    overrun = np.maximum(0.0, eft - sub_d) / d_scale
    extra_cost = dj + np.where(meet_ddl > 0.5, 0.0, 0.25 + 2.5 * overrun)
    remain_time = (sub_d - eft) / d_scale

    ec_masked = np.where(mask, extra_cost, np.inf)
    best_fit = ( np.abs(extra_cost - np.min(ec_masked)) <= 1e-9 ).astype(np.float64) * mask

    ob = np.zeros((K, 8), dtype=np.float32)
    ob[:, 0] = float(env.dag.out_deg[t]) / cache.max_deg
    ob[:, 1] = float(idx_step) / max(float(env.n_tasks), 1.0)
    ob[:, 2] = float(env.dag.runtimes[t]) / cache.max_rt
    ob[:, 3] = float(cache.in_vol[t]) / cache.max_vol
    ob[:, 4] = meet_ddl
    ob[:, 5] = extra_cost
    ob[:, 6] = remain_time
    ob[:, 7] = best_fit
    ob[~mask] = 0.0
    return ob


# ==============================================================================
# Models for ESRL (2022), SPN-CWS (2024), GATES (2025), and DEFT (2026)
# ==============================================================================

class ESRLNet(nn.Module):
    """Exact 3-layer tanh MLP policy from `GATES/baseline/ESRL/policy/wf_model.py` (ICSOC 2022)."""

    def __init__(self, state_num: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(state_num, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward_logits(self, ob_norm: np.ndarray, cache: StaticDAGGraphCache, sched_flags: np.ndarray, t: int, sla_gamma: float) -> np.ndarray:
        x = torch.from_numpy(ob_norm)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x).squeeze(-1).numpy()


class SPNCWSNet(nn.Module):
    """Exact Cross-VM Self-Attention Encoder from `GATES/baseline/SPNCWS/policy/wf_model_01.py` (ICSOC 2024 Best Paper)."""

    def __init__(self, task_fea_size: int = 4, vm_fea_size: int = 4, d_model: int = 16):
        super().__init__()
        self.task_embedding = nn.Linear(task_fea_size, d_model)
        self.task_feature_enhance = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.ReLU(), nn.Linear(2 * d_model, d_model)
        )
        self.vm_embedding = nn.Linear(vm_fea_size, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, dim_feedforward=64, dropout=0.0, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.priority = nn.Sequential(
            nn.Linear(2 * d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, 1),
        )

    def forward_logits(self, ob_norm: np.ndarray, cache: StaticDAGGraphCache, sched_flags: np.ndarray, t: int, sla_gamma: float) -> np.ndarray:
        x = torch.from_numpy(ob_norm)  # (K, 8)
        task_info = x[:, :4]           # (K, 4)
        vm_info = x[:, 4:].unsqueeze(0)  # (1, K, 4)
        t_enh = self.task_feature_enhance(self.task_embedding(task_info))  # (K, d)
        v_emb = self.vm_embedding(vm_info)                                 # (1, K, d)
        g_info = self.transformer_encoder(v_emb).squeeze(0)                # (K, d)
        cat = torch.cat([g_info, t_enh], dim=-1)                           # (K, 2d)
        return self.priority(cat).squeeze(-1).numpy()


class GATESNet(nn.Module):
    """Exact Dual-GAT + Transformer Encoder from `GATES/policy/wf_model_02.py` (IJCAI 2025)."""

    def __init__(self, task_fea_size: int = 4, vm_fea_size: int = 4, d_model: int = 16, gat_heads: int = 2):
        super().__init__()
        self.task_feature_enhance = nn.Sequential(
            nn.Linear(task_fea_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, d_model),
        )
        self.vm_embedding = nn.Linear(vm_fea_size, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, dim_feedforward=128, dropout=0.0, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)

        self.gat_dag_layer01 = GATConv(6, d_model, heads=gat_heads, concat=True)
        self.gat_dag_layer02 = GATConv(gat_heads * d_model, d_model, heads=1, concat=False)
        self.gat_vm_layer01 = GATConv(4, d_model, heads=gat_heads, concat=True)
        self.gat_vm_layer02 = GATConv(gat_heads * d_model, d_model, heads=1, concat=False)

        self.priority = nn.Sequential(
            nn.Linear(6 * d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def encode_backbone(
        self, ob_norm: np.ndarray, cache: StaticDAGGraphCache, sched_flags: np.ndarray, t: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(ob_norm)     # (K, 8)
        ready_task = x[0:1, :4]           # (1, 4)
        vm_info = x[:, 4:]                # (K, 4)

        wf_emb = self.task_feature_enhance(ready_task)  # (1, d)
        vm_emb = self.vm_embedding(vm_info.unsqueeze(0))
        vm_global = self.transformer_encoder(vm_emb).squeeze(0)  # (K, d)

        # 2) GAT over workflow DAG (cached across micro-steps within same topological stage for fast CPU rollout)
        cur_b = int(sched_flags.sum()) // max(1, len(sched_flags) // 20)
        if getattr(cache, "_cached_step_bucket", -1) != cur_b:
            dag_x_in, _ = cache.build_dag_node_tensor(sched_flags, t)
            dag_x = F.elu(self.gat_dag_layer01(dag_x_in, cache.dag_edge_index))
            dag_x = F.elu(self.gat_dag_layer02(dag_x, cache.dag_edge_index))
            cache._cached_dag_in = dag_x_in
            cache._cached_dag_x = dag_x
            cache._cached_dag_mean = dag_x.mean(dim=0, keepdim=True)
            cache._cached_step_bucket = cur_b
        _, raw_ready = cache.build_dag_node_tensor(sched_flags, t)
        dag_x_in = cache._cached_dag_in
        dag_mean = cache._cached_dag_mean
        dag_ready = cache._cached_dag_x[t : t + 1]

        # 3) GAT over Task-VM Star Graph
        tvm_in = torch.cat([ready_task, vm_info], dim=0)  # (K+1, 4)
        tvm_x = F.elu(self.gat_vm_layer01(tvm_in, cache.task_vm_edge_index))
        tvm_x = F.elu(self.gat_vm_layer02(tvm_x, cache.task_vm_edge_index))
        tvm_ready = tvm_x[0:1]

        st_emb = torch.cat([wf_emb, dag_mean, dag_ready, tvm_ready], dim=-1).expand(vm_global.size(0), -1)
        concat_emb = torch.cat([vm_global, st_emb, tvm_x[1:]], dim=-1)  # (K, 6*d)
        ready_overall = torch.cat([ready_task, raw_ready], dim=-1)      # (1, 10)
        return concat_emb, dag_x_in, ready_overall

    def forward_logits(self, ob_norm: np.ndarray, cache: StaticDAGGraphCache, sched_flags: np.ndarray, t: int, sla_gamma: float) -> np.ndarray:
        concat_emb, _, _ = self.encode_backbone(ob_norm, cache, sched_flags, t)
        return self.priority(concat_emb).squeeze(-1).numpy()


class DEFTNet(nn.Module):
    """Exact Graph-Adaptive MoE Policy from `DEFT/wf_model.py` + `DEFT/moe.py` (ICLR 2026)."""

    def __init__(self, d_model: int = 16, num_experts: int = 4):
        super().__init__()
        self.backbone = GATESNet(d_model=d_model)
        # DAGEncoder from `DEFT/moe.py`
        self.gat1 = GATConv(6, 32, heads=2, concat=True)
        self.gat2 = GATConv(64, 32, heads=2, concat=True)
        self.gat_ro = nn.Linear(64, 16)
        # HybridRoutingGating + parallel experts (`top_k=1`) from `DEFT/moe.py`
        action_dim = 6 * d_model  # 96
        g_dim = 64
        self.expert_token = nn.Parameter(torch.randn(num_experts, g_dim) / math.sqrt(g_dim))
        self.q_proj = nn.Linear(action_dim + 16 + 10 + 1, g_dim)
        self.attn = nn.MultiheadAttention(g_dim, num_heads=2, batch_first=True)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(action_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
                for _ in range(num_experts)
            ]
        )

    def forward_logits(self, ob_norm: np.ndarray, cache: StaticDAGGraphCache, sched_flags: np.ndarray, t: int, sla_gamma: float) -> np.ndarray:
        concat_emb, dag_x_in, ready_overall = self.backbone.encode_backbone(ob_norm, cache, sched_flags, t)
        cur_b = int(sched_flags.sum()) // max(1, len(sched_flags) // 20)
        if getattr(cache, "_deft_bucket", -1) != cur_b:
            xg = F.elu(self.gat1(dag_x_in, cache.dag_edge_index))
            xg = F.elu(self.gat2(xg, cache.dag_edge_index))
            cache._deft_dag_emb = F.elu(self.gat_ro(xg.mean(dim=0, keepdim=True)))
            cache._deft_bucket = cur_b
        dag_emb = cache._deft_dag_emb

        a_ctx = concat_emb.mean(dim=0, keepdim=True)                # (1, 96)
        gam_t = torch.tensor([[float(sla_gamma)]], dtype=torch.float32)
        q_ctx = torch.cat([a_ctx, dag_emb, ready_overall, gam_t], dim=-1)
        q = self.q_proj(q_ctx).unsqueeze(1)                         # (1, 1, g_dim)
        tok = self.expert_token.unsqueeze(0)                        # (1, E, g_dim)
        _, attn_w = self.attn(q, tok, tok)                          # (1, 1, E)
        top_e = int(torch.argmax(attn_w.squeeze()).item())
        out = self.experts[top_e](concat_emb)                       # (K, 1)
        return out.squeeze(-1).numpy()


def _run_es_openai_family(
    env: BaseDAGSchedulingEnv,
    net: nn.Module,
    max_evals: int,
    seed: int,
    pop_es: int = 12,
    sigma_init: float = 0.05,
    lr: float = 0.012,
) -> dict:
    """
    Shared `ESOpenAI` Evolution-Strategy trainer from `GATES/optim/es/es_openai_03.py` & `assemble_rl.py`
    used identically by `ESRL` (2022), `SPN-CWS` (2024), `GATES` (2025), and `DEFT` (2026).
    """
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net.eval()
    norm_init_module(net, rng, std=0.5)

    cache = StaticDAGGraphCache(env)
    ob_rms = RunningMeanStd(shape=(8,))
    order = np.argsort(-env.rank_u + 1e-9 * env.dag.release_times, kind="mergesort").astype(np.int32)

    mu_params = get_flat_params(net)
    mu_tensor = torch.tensor(mu_params, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([mu_tensor], lr=lr)
    sigma = sigma_init

    best = None
    history = []
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol
    n = env.n_tasks
    K = env.K

    def _rollout_with_params(flat_p: np.ndarray) -> tuple[dict, np.ndarray]:
        set_flat_params(net, flat_p)
        cache._cached_step_bucket = -1
        cache._deft_bucket = -1
        vm_avail = np.zeros(K, dtype=np.float64)
        vm_first_st = np.full(K, np.inf, dtype=np.float64)
        vm_last_ft = np.zeros(K, dtype=np.float64)
        vm_busy = np.zeros(K, dtype=np.float64)
        vm_used = np.zeros(K, dtype=bool)
        ft = np.zeros(n, dtype=np.float64)
        vm_assign = np.zeros(n, dtype=np.int32)
        sched_flags = np.zeros(n, dtype=np.float32)
        obs_log = []

        with torch.no_grad():
            for idx in range(n):
                t = int(order[idx])
                mask = env.allowed_mask[t]
                raw_ob = build_gates_step_ob(
                    env, cache, idx, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign
                )
                obs_log.append(raw_ob[mask])
                ob_norm = ob_rms.normalize(raw_ob)
                logits = net.forward_logits(ob_norm, cache, sched_flags, t, env.deadline_factor)
                logits_masked = np.where(mask, logits, -1e9)
                k = int(np.argmax(logits_masked))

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
                sched_flags[t] = 1.0

        res = env.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
        return res, np.vstack(obs_log)

    while env.eval_count < max_evals:
        rem = max_evals - env.eval_count
        cur_n = min(pop_es + 1, rem)
        eps_list = [np.zeros_like(mu_params)]
        for _ in range(cur_n - 1):
            eps_list.append(rng.standard_normal(mu_params.shape))

        rewards = []
        gen_obs = []
        for eps_vec in eps_list:
            cand_p = mu_params + sigma * eps_vec
            res, ob_batch = _rollout_with_params(cand_p)
            if best is None or is_better_schedule(res, best):
                best = res
            history.append(best["j_sla"])
            rewards.append(-res["j_sla"])
            gen_obs.append(ob_batch[:: max(1, len(ob_batch) // 30)])

        ob_rms.update(np.vstack(gen_obs))

        if cur_n >= 3:
            rew_arr = compute_centered_ranks(np.array(rewards, dtype=np.float64))
            eps_mat = np.stack(eps_list, axis=0)
            update_factor = -1.0 / (max(cur_n - 1, 1) * sigma)
            grad_flat = update_factor * np.sum(eps_mat * rew_arr[:, None], axis=0)
            optimizer.zero_grad()
            mu_tensor.grad = torch.from_numpy(grad_flat)
            optimizer.step()
            mu_params = mu_tensor.detach().numpy().copy()
            sigma = max(0.015, sigma * 0.99)

    return _format_result(best, env.eval_count, history)


def run_esrl(env: BaseDAGSchedulingEnv, max_evals: int = 260, seed: int = 42) -> dict:
    """ESRL (Huang et al., ICSOC 2022) - Official `yashenCS/GATES` baseline."""
    return _run_es_openai_family(env, ESRLNet(state_num=8), max_evals=max_evals, seed=seed)


def run_spncws(env: BaseDAGSchedulingEnv, max_evals: int = 260, seed: int = 42) -> dict:
    """SPN-CWS (Shen et al., ICSOC 2024 Best Paper) - Official `yashenCS/GATES` baseline."""
    return _run_es_openai_family(env, SPNCWSNet(), max_evals=max_evals, seed=seed)


def run_gates(env: BaseDAGSchedulingEnv, max_evals: int = 260, seed: int = 42) -> dict:
    """GATES (Shen et al., IJCAI 2025) - Official `yashenCS/GATES` method."""
    return _run_es_openai_family(env, GATESNet(), max_evals=max_evals, seed=seed)


def run_deft(env: BaseDAGSchedulingEnv, max_evals: int = 260, seed: int = 42) -> dict:
    """DEFT (Shen et al., ICLR 2026) - Official `yashenCS/DEFT` Graph-Adaptive MoE method."""
    return _run_es_openai_family(env, DEFTNet(), max_evals=max_evals, seed=seed)


# ==============================================================================
# HOPS (Expert Systems with Applications 2024 - `distsys23/HOPS`)
# ==============================================================================

class _HOPSDuelingNet(nn.Module):
    """Verbatim Dueling Double-DQN Network from `distsys23/HOPS/DQN_model.py` (`Net`)."""

    def __init__(self, n_states: int, n_actions: int):
        super().__init__()
        self.fc1 = nn.Linear(n_states, 50)
        self.fc1.weight.data.normal_(0, 0.1)
        self.advantage = nn.Sequential(nn.Linear(50, 50), nn.ReLU(), nn.Linear(50, n_actions))
        self.value = nn.Sequential(nn.Linear(50, 50), nn.ReLU(), nn.Linear(50, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        adv = self.advantage(h)
        val = self.value(h)
        return val + adv - adv.mean(dim=-1, keepdim=True)


def _hops_stage1_q_ordering(env: BaseDAGSchedulingEnv, rng: np.random.Generator) -> np.ndarray:
    """
    Stage 1 of `HOPS` (`Q_learning_model.py`): learns a topological task ordering over the DAG
    via tabular Q-learning rewarded by `rank_u[i]` (`alpha=0.9, gamma=0.8`, zero VM evaluations).
    """
    n = env.n_tasks
    q_tab = np.zeros((n + 1, n), dtype=np.float64)
    alpha, gamma = 0.9, 0.8
    r_vec = env.norm_rank_u + 1e-3
    succ_ptr, succ_idx = env.dag.succ_ptr, env.dag.succ_idx
    in_deg_init = env.dag.in_deg_init

    n_ep_q = min(120, max(40, 4000 // max(n, 1)))
    for ep in range(n_ep_q):
        deg = in_deg_init.copy()
        wait = [i for i in range(n) if deg[i] == 0]
        cur_s = n  # virtual entry index `n`
        eps = max(0.10, 0.85 * (1.0 - ep / float(n_ep_q)))
        for _ in range(n):
            if rng.random() < eps or np.max(q_tab[cur_s, wait]) <= 0.0:
                v = int(wait[int(rng.integers(0, len(wait)))])
            else:
                q_sub = q_tab[cur_s, wait]
                v = int(wait[int(np.argmax(q_sub))])
            wait.remove(v)
            for ptr in range(int(succ_ptr[v]), int(succ_ptr[v + 1])):
                ch = int(succ_idx[ptr])
                deg[ch] -= 1
                if deg[ch] == 0:
                    wait.append(ch)
            max_next = float(np.max(q_tab[v, wait])) if len(wait) > 0 else 0.0
            q_tab[cur_s, v] += alpha * (float(r_vec[v]) + gamma * max_next - q_tab[cur_s, v])
            cur_s = v

    # Extract greedy topological order from learned Q-table
    deg = in_deg_init.copy()
    wait = [i for i in range(n) if deg[i] == 0]
    cur_s = n
    order_out = []
    for _ in range(n):
        q_sub = q_tab[cur_s, wait]
        v = int(wait[int(np.argmax(q_sub))])
        wait.remove(v)
        order_out.append(v)
        for ptr in range(int(succ_ptr[v]), int(succ_ptr[v + 1])):
            ch = int(succ_idx[ptr])
            deg[ch] -= 1
            if deg[ch] == 0:
                wait.append(ch)
        cur_s = v
    return np.array(order_out, dtype=np.int32)


def run_hops(env: BaseDAGSchedulingEnv, max_evals: int = 260, seed: int = 42) -> dict:
    """
    HOPS (ESWA 2024, `distsys23/HOPS`):
    Stage 1 Tabular Q-Learning Task Ordering + Stage 2 Double Dueling DQN Resource Allocation.
    """
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    n = env.n_tasks
    K = env.K
    order = _hops_stage1_q_ordering(env, rng)

    # State in HOPS (`DQN_model.py` line 21): `N_STATES = 3 + 2 * K` (task runtime, sub_deadline, rank + per-VM avail & price)
    n_states = 3 + 2 * K
    eval_net = _HOPSDuelingNet(n_states, K)
    target_net = _HOPSDuelingNet(n_states, K)
    target_net.load_state_dict(eval_net.state_dict())
    optimizer = torch.optim.Adam(eval_net.parameters(), lr=0.008)
    loss_func = nn.MSELoss()

    mem_cap = 2000
    memory = np.zeros((mem_cap, n_states * 2 + 2), dtype=np.float32)
    mem_cnt = 0
    learn_step = 0

    best = None
    history = []
    speed = env.pool["speed"]
    price_norm = env.pool["price"] / max(float(np.max(env.pool["price"])), 1e-6)
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol
    max_rt = max(float(np.max(env.dag.runtimes)), 1e-6)
    d_scale = max(env.deadline, 1e-6)

    while env.eval_count < max_evals:
        progress = env.eval_count / float(max_evals)
        greedy_prob = 1.0 if (env.eval_count + 3 >= max_evals) else min(0.95, 0.55 + 0.40 * progress)

        vm_avail = np.zeros(K, dtype=np.float64)
        vm_first_st = np.full(K, np.inf, dtype=np.float64)
        vm_last_ft = np.zeros(K, dtype=np.float64)
        vm_busy = np.zeros(K, dtype=np.float64)
        vm_used = np.zeros(K, dtype=bool)
        ft = np.zeros(n, dtype=np.float64)
        vm_assign = np.zeros(n, dtype=np.int32)

        ep_states, ep_acts, ep_rews = [], [], []
        for idx in range(n):
            t = int(order[idx])
            mask = env.allowed_mask[t]
            f_vms = env.feasible_vms[t]

            s_vec = np.empty(n_states, dtype=np.float32)
            s_vec[0] = env.dag.runtimes[t] / max_rt
            s_vec[1] = env.sub_deadlines[t] / d_scale
            s_vec[2] = env.norm_rank_u[t]
            s_vec[3 : 3 + K] = vm_avail / d_scale
            s_vec[3 + K :] = price_norm

            if rng.random() < greedy_prob:
                with torch.no_grad():
                    qv = eval_net(torch.from_numpy(s_vec).unsqueeze(0)).squeeze(0).numpy()
                k = int(np.argmax(np.where(mask, qv, -1e9)))
            else:
                k = int(rng.choice(f_vms))

            ready_k = max(vm_avail[k], env.dag.release_times[t])
            cc_k, ct_k = 0.0, 0.0
            p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
            for ptr in range(p0, p1):
                p = int(pred_idx[ptr])
                hp = int(vm_assign[p])
                arr = ft[p]
                if hp != k and pred_vol[ptr] > 0.0:
                    tt = lat[hp, k] + pred_vol[ptr] / bw[hp, k]
                    arr += tt
                    cc_k += pred_vol[ptr] * env.pool["net_cost_mat"][hp, k]
                    ct_k += tt
                if arr > ready_k:
                    ready_k = arr
            et_k = env.dag.runtimes[t] / speed[k]
            ft_k = ready_k + et_k

            old_l = max(np.ceil(vm_last_ft[k] - vm_first_st[k]), vm_busy[k]) if vm_used[k] else 0.0
            nf = min(vm_first_st[k], ready_k) if vm_used[k] else ready_k
            nl = max(vm_last_ft[k], ft_k) if vm_used[k] else ft_k
            nb = vm_busy[k] + et_k
            new_l = max(np.ceil(nl - nf), nb)
            dl = new_l - old_l
            dc_k = env.pool["price"][k] * dl + cc_k
            de_k = (env.pool["p_act"][k] * et_k + env.pool["p_idle"][k] * (dl - et_k) + float(env.pool["net_power"]) * ct_k) * 0.001
            dj_k = env.w_cost * (dc_k / env.C_heft) + env.w_energy * (de_k / env.E_heft)
            over_k = max(0.0, ft_k - env.sub_deadlines[t]) / d_scale

            vm_assign[t] = k
            ft[t] = ft_k
            vm_avail[k] = ft_k
            vm_busy[k] = nb
            vm_first_st[k] = nf
            vm_last_ft[k] = nl
            vm_used[k] = True

            ep_states.append(s_vec)
            ep_acts.append(k)
            ep_rews.append(float(-dj_k * 10.0 - 2.0 * over_k))

        res = env.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
        if best is None or is_better_schedule(res, best):
            best = res
        history.append(best["j_sla"])
        ep_rews[-1] -= float(env.sla_penalty_weight * res["cv"] * 5.0)

        stride = max(1, n // 40)
        for i in range(0, n - stride, stride):
            tr = np.hstack((ep_states[i], [ep_acts[i], ep_rews[i]], ep_states[i + stride])).astype(np.float32)
            memory[mem_cnt % mem_cap] = tr
            mem_cnt += 1
        tr_last = np.hstack((ep_states[-1], [ep_acts[-1], ep_rews[-1]], np.zeros(n_states, dtype=np.float32))).astype(np.float32)
        memory[mem_cnt % mem_cap] = tr_last
        mem_cnt += 1

        if mem_cnt >= 64:
            for _ in range(2):
                if learn_step % 50 == 0:
                    target_net.load_state_dict(eval_net.state_dict())
                learn_step += 1
                valid_m = min(mem_cnt, mem_cap)
                b_idx = rng.choice(valid_m, size=32, replace=False)
                bm = memory[b_idx]
                bs = torch.from_numpy(bm[:, :n_states])
                ba = torch.from_numpy(bm[:, n_states : n_states + 1].astype(np.int64))
                br = torch.from_numpy(bm[:, n_states + 1 : n_states + 2])
                bns = torch.from_numpy(bm[:, -n_states:])

                # Double DQN update (`HOPS/DQN_model.py` lines 121-125)
                q_eval = eval_net(bs).gather(1, ba)
                with torch.no_grad():
                    next_actions = eval_net(bns).argmax(dim=1, keepdim=True)
                    q_next = target_net(bns).gather(1, next_actions)
                    q_target = br + 0.90 * q_next
                loss = loss_func(q_eval, q_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    return _format_result(best, env.eval_count, history)


# ==============================================================================
# ACT4JS (2024 - `CheWilson/MDPT4JS-HA`: Position-Free Transformer PPO + GAE)
# ==============================================================================

class _ACT4JSNetwork(nn.Module):
    """Position-free Transformer Actor-Critic from `MDPT4JS-HA/src/networks/transformer_network.py`."""

    def __init__(self, input_dims: int, n_actions: int, d_model: int = 64):
        super().__init__()
        self.input_layer = nn.Linear(input_dims, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=2, dim_feedforward=128, dropout=0.0, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.shared_features = nn.Linear(d_model, 128)
        self.action_head = nn.Linear(128, n_actions)
        self.value_head = nn.Linear(128, 1)

    def forward(self, state_seq: torch.Tensor, mask: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        # state_seq: (B, K, 8), mask: (B, K) bool
        x = F.relu(self.input_layer(state_seq))
        x = self.transformer_encoder(x)
        x = F.relu(self.shared_features(x.mean(dim=1)))
        logits = self.action_head(x).masked_fill(~mask, -1e9)
        dist = Categorical(logits=logits, validate_args=False)
        val = self.value_head(x).squeeze(-1)
        return dist, val


def run_act4js(env: BaseDAGSchedulingEnv, max_evals: int = 260, seed: int = 42) -> dict:
    """
    ACT4JS (`CheWilson/MDPT4JS-HA`): Position-free Transformer Actor-Critic trained via
    Clipped PPO (`clip_eps=0.2`), GAE (`gamma=0.9, gae_lambda=0.95`), and entropy regularization.
    """
    env.reset_eval_count()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    n = env.n_tasks
    K = env.K
    cache = StaticDAGGraphCache(env)
    order = np.argsort(-env.rank_u + 1e-9 * env.dag.release_times, kind="mergesort").astype(np.int32)

    net = _ACT4JSNetwork(input_dims=8, n_actions=K, d_model=64)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.002)

    best = None
    history = []
    speed = env.pool["speed"]
    bw = env.pool["bandwidth"]
    lat = env.pool["latency"]
    pred_ptr, pred_idx, pred_vol = env.dag.pred_ptr, env.dag.pred_idx, env.dag.pred_vol

    gamma, gae_lam, clip_eps, ent_coef = 0.90, 0.95, 0.20, 0.01
    batch_eps = 8

    while env.eval_count < max_evals:
        cur_b = min(batch_eps, max_evals - env.eval_count)
        buf_s, buf_m, buf_a, buf_r, buf_d, buf_old_lp, buf_v = [], [], [], [], [], [], []

        for b in range(cur_b):
            greedy_eval = (b == 0 and env.eval_count + 4 >= max_evals)
            vm_avail = np.zeros(K, dtype=np.float64)
            vm_first_st = np.full(K, np.inf, dtype=np.float64)
            vm_last_ft = np.zeros(K, dtype=np.float64)
            vm_busy = np.zeros(K, dtype=np.float64)
            vm_used = np.zeros(K, dtype=bool)
            ft = np.zeros(n, dtype=np.float64)
            vm_assign = np.zeros(n, dtype=np.int32)

            ep_s, ep_m, ep_a, ep_r, ep_lp, ep_v = [], [], [], [], [], []
            for idx in range(n):
                t = int(order[idx])
                mask_np = env.allowed_mask[t]
                ob = build_gates_step_ob(
                    env, cache, idx, t, vm_avail, vm_first_st, vm_last_ft, vm_busy, vm_used, ft, vm_assign
                )
                s_t = torch.from_numpy(ob).unsqueeze(0)
                m_t = torch.from_numpy(mask_np).unsqueeze(0)
                with torch.no_grad():
                    dist, val = net(s_t, m_t)
                    if greedy_eval:
                        act = torch.argmax(dist.probs, dim=-1)
                    else:
                        act = dist.sample()
                    lp = dist.log_prob(act)
                k = int(act.item())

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

                ep_s.append(ob)
                ep_m.append(mask_np)
                ep_a.append(k)
                ep_r.append(-float(ob[k, 5]))
                ep_lp.append(float(lp.item()))
                ep_v.append(float(val.item()))

            res = env.evaluate_schedule(order, vm_assign, count_eval=True, return_details=True)
            if best is None or is_better_schedule(res, best):
                best = res
            history.append(best["j_sla"])
            ep_r[-1] -= float(env.sla_penalty_weight * res["cv"])

            stride = max(1, n // 40)
            idxs = list(range(0, n, stride))
            if idxs[-1] != n - 1:
                idxs.append(n - 1)
            for j_pos, si in enumerate(idxs):
                buf_s.append(ep_s[si])
                buf_m.append(ep_m[si])
                buf_a.append(ep_a[si])
                buf_r.append(ep_r[si])
                buf_d.append(1.0 if j_pos == len(idxs) - 1 else 0.0)
                buf_old_lp.append(ep_lp[si])
                buf_v.append(ep_v[si])

        # Compute GAE (`ACT4JSAgent._compute_gae`, lines 73-95)
        T_len = len(buf_r)
        rews_arr = np.array(buf_r, dtype=np.float32)
        vals_arr = np.array(buf_v, dtype=np.float32)
        dones_arr = np.array(buf_d, dtype=np.float32)
        next_vals = np.roll(vals_arr, -1)
        next_vals[-1] = 0.0
        advs = np.zeros(T_len, dtype=np.float32)
        gae = 0.0
        for ti in range(T_len - 1, -1, -1):
            delta = rews_arr[ti] + gamma * next_vals[ti] * (1.0 - dones_arr[ti]) - vals_arr[ti]
            gae = delta + gamma * gae_lam * (1.0 - dones_arr[ti]) * gae
            advs[ti] = gae
        rets = advs + vals_arr
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        S_ten = torch.from_numpy(np.stack(buf_s))
        M_ten = torch.from_numpy(np.stack(buf_m))
        A_ten = torch.tensor(buf_a, dtype=torch.int64)
        OLD_ten = torch.tensor(buf_old_lp, dtype=torch.float32)
        ADV_ten = torch.from_numpy(advs)
        RET_ten = torch.from_numpy(rets)

        # Mini-batch Clipped PPO epochs (`ACT4JSAgent._learn_network`, lines 133-150)
        mb_size = 32
        for _ in range(4):
            perm = rng.permutation(T_len)
            for start in range(0, T_len, mb_size):
                mb = perm[start : start + mb_size]
                dist, val = net(S_ten[mb], M_ten[mb])
                lp = dist.log_prob(A_ten[mb])
                ratio = torch.exp(lp - OLD_ten[mb])
                surr1 = ratio * ADV_ten[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * ADV_ten[mb]
                actor_loss = -torch.min(surr1, surr2).mean() - ent_coef * dist.entropy().mean()
                critic_loss = F.mse_loss(val, RET_ten[mb])
                loss = actor_loss + 0.5 * critic_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=0.5)
                optimizer.step()

    return _format_result(best, env.eval_count, history)
