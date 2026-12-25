"""
Real-World Cloud & Cloud-Edge DAG Scheduling Environments for Evolutionary RL Evaluation.

Covers three authentic distributed systems scenarios (zero synthetic DTLZ/WFG benchmarks):
  1. Scenario 1 - Heterogeneous IaaS Cloud Scientific Workflow Scheduling:
     Authentic USC Pegasus DAX workflows (Montage, CyberShake, Epigenomics, Inspiral, Sipht;
     24 to 1,000 tasks) on 5 EC2-inspired VM tiers (K = 15 instances) under SLA deadlines.
  2. Scenario 2 - Collaborative 3-Tier Cloud-Edge Microservice & AI-Inference DAG Offloading:
     Device-Edge-Cloud continuum (K = 12 nodes: IoT terminals, MEC edge servers, cloud GPU/CPU VMs)
     with asymmetric LAN/WAN bandwidth, WAN propagation latency, and memory/affinity constraints.
  3. Scenario 3 - Dynamic Multi-Workflow Online Cluster Scheduling & Stochastic Cloud Execution:
     Staggered multi-workflow arrivals competing for shared cluster VMs with per-workflow SLAs,
     plus Monte-Carlo stochastic evaluation under VM CPU stragglers and bandwidth fluctuations.

Every environment enforces a strict `eval_count` counter so all iterative algorithms (EA, Tabular
QL-EA, DQN, PPO, and PD-CEAC) are compared under an identical schedule evaluation budget.
"""

from __future__ import annotations
import os
import xml.etree.ElementTree as ET
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DAX_DIR = os.path.join(_REPO_ROOT, "data", "pegasus")
DEFAULT_WFC_DIR = os.path.join(_REPO_ROOT, "data", "wfcommons")

# Five Amazon EC2-inspired heterogeneous IaaS VM tiers (3 instances per tier -> K = 15 VMs)
CLOUD_VM_TIERS = [
    # (tier_name, speed_factor, price_per_sec_usd, active_power_W, idle_power_W, vcpu_cores)
    ("t3.small",   1.0,  0.0040,  45.0,  16.0,   2),
    ("m5.large",   2.0,  0.0110,  88.0,  28.0,   2),
    ("c5.xlarge",  4.0,  0.0280, 178.0,  50.0,   4),
    ("c5.2xlarge", 6.5,  0.0560, 315.0,  82.0,   8),
    ("c5.4xlarge", 10.0, 0.1050, 545.0, 130.0,  16),
]


class DAGStructure:
    """CSR graph representation of a task-dependency DAG with release times and resource masks."""

    def __init__(
        self,
        name: str,
        runtimes: np.ndarray,
        edges: list[tuple[int, int, float]],
        release_times: np.ndarray | None = None,
        task_wf_id: np.ndarray | None = None,
        allowed_mask: np.ndarray | None = None,
    ):
        n = len(runtimes)
        self.name = name
        self.n_tasks = n
        self.runtimes = np.asarray(runtimes, dtype=np.float64)
        self.release_times = (
            np.zeros(n, dtype=np.float64)
            if release_times is None
            else np.asarray(release_times, dtype=np.float64)
        )
        self.task_wf_id = (
            np.zeros(n, dtype=np.int32)
            if task_wf_id is None
            else np.asarray(task_wf_id, dtype=np.int32)
        )
        self.allowed_mask = allowed_mask  # shape (n, K) bool or None

        preds: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        succs: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        in_deg = np.zeros(n, dtype=np.int32)

        for p_idx, c_idx, vol_mb in edges:
            preds[c_idx].append((p_idx, float(vol_mb)))
            succs[p_idx].append((c_idx, float(vol_mb)))
            in_deg[c_idx] += 1

        self.in_deg_init = in_deg
        pred_ptr = np.zeros(n + 1, dtype=np.int32)
        pred_idx_list, pred_vol_list = [], []
        for i in range(n):
            pred_ptr[i + 1] = pred_ptr[i] + len(preds[i])
            for p_i, v_mb in preds[i]:
                pred_idx_list.append(p_i)
                pred_vol_list.append(v_mb)
        self.pred_ptr = pred_ptr
        self.pred_idx = np.array(pred_idx_list, dtype=np.int32)
        self.pred_vol = np.array(pred_vol_list, dtype=np.float64)

        succ_ptr = np.zeros(n + 1, dtype=np.int32)
        succ_idx_list, succ_vol_list = [], []
        for i in range(n):
            succ_ptr[i + 1] = succ_ptr[i] + len(succs[i])
            for s_i, v_mb in succs[i]:
                succ_idx_list.append(s_i)
                succ_vol_list.append(v_mb)
        self.succ_ptr = succ_ptr
        self.succ_idx = np.array(succ_idx_list, dtype=np.int32)
        self.succ_vol = np.array(succ_vol_list, dtype=np.float64)
        self.n_edges = len(pred_idx_list)

        # Canonical topological sort & level computation (Kahn's algorithm)
        deg = in_deg.copy()
        level = np.zeros(n, dtype=np.int32)
        queue = [i for i in range(n) if deg[i] == 0]
        topo_order = []
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            topo_order.append(u)
            for ptr in range(succ_ptr[u], succ_ptr[u + 1]):
                v = self.succ_idx[ptr]
                if level[u] + 1 > level[v]:
                    level[v] = level[u] + 1
                deg[v] -= 1
                if deg[v] == 0:
                    queue.append(v)

        self.topo_order = np.array(topo_order, dtype=np.int32)
        self.level = level
        self.n_levels = int(np.max(level)) + 1 if n > 0 else 0
        self.out_deg = succ_ptr[1:] - succ_ptr[:-1]
        self.in_deg = pred_ptr[1:] - pred_ptr[:-1]


def load_pegasus_dax(xml_path: str, name: str | None = None) -> DAGStructure:
    """Parse an authentic USC Pegasus DAX (.xml) scientific workflow."""
    ns = "{http://pegasus.isi.edu/schema/DAX}"
    tree = ET.parse(xml_path)
    root = tree.getroot()
    jobs = root.findall(f"./{ns}job")
    children_xml = root.findall(f"./{ns}child")

    n = len(jobs)
    id_to_idx: dict[str, int] = {}
    runtimes = np.zeros(n, dtype=np.float64)
    out_files: list[dict[str, float]] = [dict() for _ in range(n)]
    in_files: list[dict[str, float]] = [dict() for _ in range(n)]

    for idx, job in enumerate(jobs):
        jid = job.attrib["id"]
        id_to_idx[jid] = idx
        runtimes[idx] = max(float(job.attrib.get("runtime", 1.0)), 0.05)
        for u in job.findall(f"./{ns}uses"):
            fname = u.attrib["file"]
            fsize_mb = max(float(u.attrib.get("size", 0.0)), 0.0) / 1e6
            link = u.attrib.get("link", "input")
            if link == "output":
                out_files[idx][fname] = fsize_mb
            else:
                in_files[idx][fname] = fsize_mb

    edges: list[tuple[int, int, float]] = []
    for ch in children_xml:
        cid_str = ch.attrib["ref"]
        if cid_str not in id_to_idx:
            continue
        c_idx = id_to_idx[cid_str]
        for prt in ch.findall(f"./{ns}parent"):
            pid_str = prt.attrib["ref"]
            if pid_str not in id_to_idx:
                continue
            p_idx = id_to_idx[pid_str]
            vol_mb = 0.0
            p_outs = out_files[p_idx]
            for fn, sz in in_files[c_idx].items():
                if fn in p_outs:
                    vol_mb += sz
            edges.append((p_idx, c_idx, vol_mb))

    wf_name = name or os.path.splitext(os.path.basename(xml_path))[0]
    return DAGStructure(name=wf_name, runtimes=runtimes, edges=edges)


def build_cloud_resource_pool(instances_per_tier: int = 3) -> dict[str, np.ndarray | float | int]:
    """Construct K = 15 heterogeneous IaaS cloud VMs across 5 EC2 instance tiers."""
    speeds, prices, p_act, p_idle, tiers, vcpus = [], [], [], [], [], []
    for t_idx, (_, spd, prc, pa, pi, cores) in enumerate(CLOUD_VM_TIERS):
        for _ in range(instances_per_tier):
            speeds.append(spd)
            prices.append(prc)
            p_act.append(pa)
            p_idle.append(pi)
            tiers.append(t_idx)
            vcpus.append(cores)
    K = len(speeds)
    tiers_arr = np.array(tiers, dtype=np.int32)
    bw = np.full((K, K), 15.0, dtype=np.float64)
    lat = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(K):
            if i == j:
                bw[i, j] = np.inf
            elif tiers_arr[i] == tiers_arr[j]:
                bw[i, j] = 25.0
                lat[i, j] = 0.001
            else:
                lat[i, j] = 0.003
    net_cost_mat = np.full((K, K), 0.0025, dtype=np.float64)
    np.fill_diagonal(net_cost_mat, 0.0)
    return {
        "K": K,
        "speed": np.array(speeds, dtype=np.float64),
        "price": np.array(prices, dtype=np.float64),
        "p_act": np.array(p_act, dtype=np.float64),
        "p_idle": np.array(p_idle, dtype=np.float64),
        "tier": tiers_arr,
        "vcpu": np.array(vcpus, dtype=np.int32),
        "bandwidth": bw,
        "latency": lat,
        "net_cost_mat": net_cost_mat,
        "net_power": 25.0,
        "billing_quantum": 1.0,
    }


def build_cloud_edge_pool() -> dict[str, np.ndarray | float | int]:
    """
    Construct 3-Tier Device-Edge-Cloud continuum resource pool (K = 12 nodes):
      - Nodes 0..1  (Tier 0 - IoT Terminal Devices): speed 0.8-1.0x, $0 rental, 18W/3W battery
      - Nodes 2..6  (Tier 1 - Edge MEC Servers):     speed 2.2-4.5x, $0.009-$0.024/s, 58-128W
      - Nodes 7..11 (Tier 2 - Remote Cloud VMs):     speed 6.5-11.5x, $0.052-$0.118/s, 265-530W
    Asymmetric LAN/WAN bandwidth and WAN backhaul propagation latency & egress charges.
    """
    specs = [
        # (tier_group, speed, price_per_s, p_act_W, p_idle_W)
        (0,  0.85, 0.0000,  16.0,   2.5),
        (0,  1.05, 0.0000,  20.0,   3.0),
        (1,  2.20, 0.0090,  58.0,  16.0),
        (1,  2.80, 0.0125,  74.0,  20.0),
        (1,  3.50, 0.0170,  96.0,  25.0),
        (1,  4.20, 0.0220, 118.0,  30.0),
        (1,  4.80, 0.0265, 136.0,  34.0),
        (2,  6.80, 0.0520, 265.0,  68.0),
        (2,  8.00, 0.0680, 330.0,  84.0),
        (2,  9.50, 0.0880, 415.0, 102.0),
        (2, 11.00, 0.1080, 490.0, 120.0),
        (2, 12.00, 0.1220, 545.0, 132.0),
    ]
    K = len(specs)
    tiers = np.array([s[0] for s in specs], dtype=np.int32)
    speeds = np.array([s[1] for s in specs], dtype=np.float64)
    prices = np.array([s[2] for s in specs], dtype=np.float64)
    p_act = np.array([s[3] for s in specs], dtype=np.float64)
    p_idle = np.array([s[4] for s in specs], dtype=np.float64)

    bw = np.zeros((K, K), dtype=np.float64)
    lat = np.zeros((K, K), dtype=np.float64)
    net_cost_mat = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(K):
            if i == j:
                bw[i, j] = np.inf
                lat[i, j] = 0.0
                net_cost_mat[i, j] = 0.0
            elif tiers[i] == 0 and tiers[j] == 0:
                bw[i, j] = 12.0   # D2D wireless
                lat[i, j] = 0.004
                net_cost_mat[i, j] = 0.0005
            elif (tiers[i] == 0 and tiers[j] == 1) or (tiers[i] == 1 and tiers[j] == 0):
                bw[i, j] = 20.0   # 5G WLAN Device <-> MEC Edge
                lat[i, j] = 0.005
                net_cost_mat[i, j] = 0.0012
            elif tiers[i] == 1 and tiers[j] == 1:
                bw[i, j] = 45.0   # High-speed Edge fibre LAN
                lat[i, j] = 0.002
                net_cost_mat[i, j] = 0.0008
            elif tiers[i] == 2 and tiers[j] == 2:
                bw[i, j] = 35.0   # Intra-cloud datacenter network
                lat[i, j] = 0.002
                net_cost_mat[i, j] = 0.0020
            else:
                bw[i, j] = 6.5    # WAN backhaul bottleneck (Device/Edge <-> Remote Cloud)
                lat[i, j] = 0.025
                net_cost_mat[i, j] = 0.0055  # WAN transit & cloud ingress/egress fee

    return {
        "K": K,
        "speed": speeds,
        "price": prices,
        "p_act": p_act,
        "p_idle": p_idle,
        "tier": tiers,
        "bandwidth": bw,
        "latency": lat,
        "net_cost_mat": net_cost_mat,
        "net_power": 28.0,
        "billing_quantum": 1.0,
    }


class BaseDAGSchedulingEnv:
    """
    Unified SLA-Constrained DAG Scheduling Environment with exact O(n + |E|) physics,
    HEFT baseline calibration, structural rank/sub-deadline preprocessing, and strict `eval_count`.
    """

    def __init__(
        self,
        dag: DAGStructure,
        pool: dict,
        deadline_factor: float = 1.25,
        w_cost: float = 0.5,
        w_energy: float = 0.5,
        sla_penalty_weight: float = 5.0,
        per_wf_deadlines: dict[int, float] | None = None,
    ):
        self.dag = dag
        self.pool = pool
        self.name = f"{dag.name}_df{deadline_factor:.2f}"
        self.n_tasks = dag.n_tasks
        self.K = int(pool["K"])
        self.w_cost = w_cost
        self.w_energy = w_energy
        self.sla_penalty_weight = sla_penalty_weight
        self.deadline_factor = deadline_factor

        if dag.allowed_mask is None:
            self.allowed_mask = np.ones((self.n_tasks, self.K), dtype=bool)
        else:
            self.allowed_mask = np.asarray(dag.allowed_mask, dtype=bool)

        self.feasible_vms = [np.where(self.allowed_mask[i])[0].astype(np.int32) for i in range(self.n_tasks)]
        self.all_allowed = np.all(self.allowed_mask, axis=1)
        bw_mat = self.pool["bandwidth"]
        with np.errstate(divide="ignore"):
            self.inv_bw = np.where(np.isfinite(bw_mat) & (bw_mat > 0.0), 1.0 / bw_mat, 0.0)
        self._precompute_ranks()

        # Strict evaluation counter (reset before each algorithm run)
        self.eval_count = 0
        self.per_wf_deadlines = per_wf_deadlines
        self.deadline = np.inf

        # Calibrate reference anchor using standard HEFT (uncounted during env construction)
        heft_order, heft_vms = self.run_heft_constructive()
        heft_res = self._simulate(heft_order, heft_vms, count_eval=False, return_details=True)
        self.T_heft = max(float(heft_res["makespan"]), 1e-6)
        self.C_heft = max(float(heft_res["cost"]), 1e-6)
        self.E_heft = max(float(heft_res["energy_kj"]), 1e-6)
        self.deadline = self.T_heft * float(deadline_factor)

        # Precompute proportional task sub-deadlines along the workflow deadline
        denom = np.maximum(self.rank_d + self.rank_u, 1e-9)
        if self.per_wf_deadlines is None:
            self.sub_deadlines = self.dag.release_times + (self.deadline - self.dag.release_times) * (
                (self.rank_d + self.w_bar) / denom
            )
        else:
            sub_d = np.zeros(self.n_tasks, dtype=np.float64)
            for i in range(self.n_tasks):
                wid = int(self.dag.task_wf_id[i])
                dw = self.per_wf_deadlines[wid]
                r0 = self.dag.release_times[i]
                sub_d[i] = r0 + max(dw - r0, 1.0) * ((self.rank_d[i] + self.w_bar[i]) / denom[i])
            self.sub_deadlines = sub_d

        self.heft_order = heft_order
        self.heft_vms = heft_vms
        self.heft_summary = self.evaluate_schedule(heft_order, heft_vms, count_eval=False)

    def reset_eval_count(self) -> None:
        self.eval_count = 0

    def _precompute_ranks(self) -> None:
        """Compute upward rank r_u, downward rank r_d, and normalized topological priority."""
        n = self.n_tasks
        speeds = self.pool["speed"]
        bw = self.pool["bandwidth"]
        finite_bw = bw[np.isfinite(bw) & (bw > 0)]
        mean_bw = float(np.mean(finite_bw)) if len(finite_bw) > 0 else 20.0

        w_bar = np.zeros(n, dtype=np.float64)
        for i in range(n):
            f_vms = self.feasible_vms[i]
            w_bar[i] = self.dag.runtimes[i] / float(np.mean(speeds[f_vms]))
        self.w_bar = w_bar

        rank_u = np.zeros(n, dtype=np.float64)
        succ_ptr, succ_idx, succ_vol = self.dag.succ_ptr, self.dag.succ_idx, self.dag.succ_vol
        for u in reversed(self.dag.topo_order):
            max_s = 0.0
            for ptr in range(succ_ptr[u], succ_ptr[u + 1]):
                v = int(succ_idx[ptr])
                cand = succ_vol[ptr] / mean_bw + rank_u[v]
                if cand > max_s:
                    max_s = cand
            rank_u[u] = w_bar[u] + max_s

        rank_d = np.zeros(n, dtype=np.float64)
        pred_ptr, pred_idx, pred_vol = self.dag.pred_ptr, self.dag.pred_idx, self.dag.pred_vol
        for u in self.dag.topo_order:
            max_p = 0.0
            for ptr in range(pred_ptr[u], pred_ptr[u + 1]):
                p = int(pred_idx[ptr])
                cand = rank_d[p] + w_bar[p] + pred_vol[ptr] / mean_bw
                if cand > max_p:
                    max_p = cand
            rank_d[u] = max_p

        self.rank_u = rank_u
        self.rank_d = rank_d
        r_min, r_max = float(np.min(rank_u)), float(np.max(rank_u))
        self.norm_rank_u = (rank_u - r_min) / max(r_max - r_min, 1e-12)

    def priority_to_topo_order(self, x_ord: np.ndarray) -> np.ndarray:
        """
        Convert continuous priority keys x_ord in [0, 1]^n into a guaranteed valid topological order
        via O(n + |E|) upward priority propagation (includes exact HEFT order when x_ord = norm_rank_u).
        """
        n = self.n_tasks
        psi = 0.55 * np.clip(x_ord, 0.0, 1.0) + 0.45 * self.norm_rank_u
        succ_ptr, succ_idx = self.dag.succ_ptr, self.dag.succ_idx
        topo = self.dag.topo_order
        eps = 1e-7
        for idx in range(n - 1, -1, -1):
            u = int(topo[idx])
            s0, s1 = int(succ_ptr[u]), int(succ_ptr[u + 1])
            for ptr in range(s0, s1):
                v = int(succ_idx[ptr])
                if psi[v] + eps > psi[u]:
                    psi[u] = psi[v] + eps
        return np.argsort(-psi, kind="mergesort").astype(np.int32)

    def repair_vm_assign(self, vm_assign: np.ndarray) -> np.ndarray:
        """Ensure every task is mapped to an allowed resource node."""
        out = np.clip(np.asarray(vm_assign, dtype=np.int32), 0, self.K - 1)
        for i in range(self.n_tasks):
            if not self.allowed_mask[i, out[i]]:
                f_vms = self.feasible_vms[i]
                out[i] = f_vms[int(out[i]) % len(f_vms)]
        return out

    def run_heft_constructive(self) -> tuple[np.ndarray, np.ndarray]:
        """Standard HEFT heuristic: descending upward rank + earliest finish time VM selection."""
        order = np.argsort(-self.rank_u + 1e-9 * self.dag.release_times, kind="mergesort").astype(np.int32)
        n = self.n_tasks
        K = self.K
        vm_avail = np.zeros(K, dtype=np.float64)
        ft = np.zeros(n, dtype=np.float64)
        vm_assign = np.zeros(n, dtype=np.int32)

        runtimes = self.dag.runtimes
        rel = self.dag.release_times
        pred_ptr, pred_idx, pred_vol = self.dag.pred_ptr, self.dag.pred_idx, self.dag.pred_vol
        speed = self.pool["speed"]
        bw = self.pool["bandwidth"]
        lat = self.pool["latency"]

        for idx in range(n):
            t = int(order[idx])
            best_k = int(self.feasible_vms[t][0])
            best_ft = np.inf
            p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
            for k in self.feasible_vms[t]:
                k_int = int(k)
                ready = max(vm_avail[k_int], rel[t])
                for ptr in range(p0, p1):
                    p = int(pred_idx[ptr])
                    h = int(vm_assign[p])
                    arr = ft[p]
                    if h != k_int and pred_vol[ptr] > 0.0:
                        arr += lat[h, k_int] + pred_vol[ptr] / bw[h, k_int]
                    if arr > ready:
                        ready = arr
                cand_ft = ready + runtimes[t] / speed[k_int]
                if cand_ft < best_ft - 1e-12:
                    best_ft = cand_ft
                    best_k = k_int
            vm_assign[t] = best_k
            ft[t] = best_ft
            vm_avail[best_k] = best_ft
        return order, vm_assign

    def _simulate(
        self,
        order: np.ndarray,
        vm_assign: np.ndarray,
        count_eval: bool = True,
        return_details: bool = False,
        speed_noise: np.ndarray | None = None,
        bw_scale: float = 1.0,
    ) -> dict:
        if count_eval:
            self.eval_count += 1

        n = self.n_tasks
        K = self.K
        runtimes = self.dag.runtimes
        rel = self.dag.release_times
        pred_ptr, pred_idx, pred_vol = self.dag.pred_ptr, self.dag.pred_idx, self.dag.pred_vol

        speed = self.pool["speed"]
        price = self.pool["price"]
        p_act = self.pool["p_act"]
        p_idle = self.pool["p_idle"]
        bw = self.pool["bandwidth"]
        lat = self.pool["latency"]
        net_cost_mat = self.pool["net_cost_mat"]
        net_power = float(self.pool["net_power"])

        st = np.zeros(n, dtype=np.float64)
        ft = np.zeros(n, dtype=np.float64)
        vm_avail = np.zeros(K, dtype=np.float64)
        vm_first_st = np.full(K, np.inf, dtype=np.float64)
        vm_last_ft = np.zeros(K, dtype=np.float64)
        vm_first_task = np.full(K, -1, dtype=np.int32)
        vm_last_task = np.full(K, -1, dtype=np.int32)
        vm_busy = np.zeros(K, dtype=np.float64)
        vm_used = np.zeros(K, dtype=bool)

        comm_cost = 0.0
        total_comm_time = 0.0

        for idx in range(n):
            t = int(order[idx])
            k = int(vm_assign[t])
            if not self.allowed_mask[t, k]:
                k = int(self.feasible_vms[t][k % len(self.feasible_vms[t])])
            ready_t = max(vm_avail[k], rel[t])

            p0, p1 = int(pred_ptr[t]), int(pred_ptr[t + 1])
            for p_ptr in range(p0, p1):
                p = int(pred_idx[p_ptr])
                h = int(vm_assign[p])
                arr = ft[p]
                if h != k:
                    vol = pred_vol[p_ptr]
                    if vol > 0.0:
                        tt = lat[h, k] + vol / (bw[h, k] * bw_scale)
                        arr += tt
                        comm_cost += vol * net_cost_mat[h, k]
                        total_comm_time += tt
                if arr > ready_t:
                    ready_t = arr

            spd_mult = 1.0 if speed_noise is None else float(speed_noise[t])
            et = runtimes[t] / (speed[k] * spd_mult)
            finish_t = ready_t + et
            st[t] = ready_t
            ft[t] = finish_t
            vm_avail[k] = finish_t
            vm_busy[k] += et
            if not vm_used[k] or ready_t < vm_first_st[k]:
                vm_first_st[k] = ready_t
                vm_first_task[k] = t
            if not vm_used[k] or finish_t >= vm_last_ft[k]:
                vm_last_ft[k] = finish_t
                vm_last_task[k] = t
            vm_used[k] = True

        makespan = float(np.max(ft))
        active_mask = vm_used
        n_active = max(int(np.count_nonzero(active_mask)), 1)

        lease_span = np.zeros(K, dtype=np.float64)
        lease_span[active_mask] = np.maximum(
            np.ceil(vm_last_ft[active_mask] - vm_first_st[active_mask]),
            vm_busy[active_mask],
        )

        exec_cost = float(np.sum(price[active_mask] * lease_span[active_mask]))
        total_cost = exec_cost + comm_cost

        idle_span = np.maximum(lease_span[active_mask] - vm_busy[active_mask], 0.0)
        energy_j = (
            float(np.sum(p_act[active_mask] * vm_busy[active_mask] + p_idle[active_mask] * idle_span))
            + net_power * total_comm_time
        )
        total_energy_kj = energy_j / 1000.0
        utilization = float(np.sum(vm_busy[active_mask])) / max(float(np.sum(lease_span[active_mask])), 1e-9)

        # SLA constraint violation CV >= 0
        if self.per_wf_deadlines is None:
            cv = max(0.0, (makespan - self.deadline) / max(self.deadline, 1e-9))
            feasible = makespan <= self.deadline + 1e-9
        else:
            cv_sum = 0.0
            feasible = True
            for wid, d_abs in self.per_wf_deadlines.items():
                mask_w = self.dag.task_wf_id == wid
                c_w = float(np.max(ft[mask_w]))
                if c_w > d_abs + 1e-9:
                    feasible = False
                    cv_sum += (c_w - d_abs) / max(d_abs, 1e-9)
            cv = cv_sum / max(len(self.per_wf_deadlines), 1)

        res = {
            "makespan": makespan,
            "cost": total_cost,
            "energy_kj": total_energy_kj,
            "utilization": min(max(utilization, 0.0), 1.0),
            "cv": cv,
            "feasible": bool(feasible),
        }
        if return_details:
            res.update(
                {
                    "st": st,
                    "ft": ft,
                    "vm_busy": vm_busy,
                    "vm_used": vm_used,
                    "vm_first_st": vm_first_st,
                    "vm_last_ft": vm_last_ft,
                    "vm_first_task": vm_first_task,
                    "vm_last_task": vm_last_task,
                    "lease_span": lease_span,
                    "order": order,
                    "vm_assign": vm_assign,
                }
            )
        return res

    def evaluate_schedule(
        self,
        order: np.ndarray,
        vm_assign: np.ndarray,
        count_eval: bool = True,
        return_details: bool = False,
    ) -> dict:
        """Evaluate (order, vm_assign) and compute normalized operational QoS objective J and J_sla."""
        res = self._simulate(order, vm_assign, count_eval=count_eval, return_details=return_details)
        norm_cost = res["cost"] / self.C_heft
        norm_energy = res["energy_kj"] / self.E_heft
        primal_j = self.w_cost * norm_cost + self.w_energy * norm_energy
        j_sla = primal_j + self.sla_penalty_weight * res["cv"]
        res["norm_cost"] = norm_cost
        res["norm_energy"] = norm_energy
        res["primal_j"] = primal_j
        res["j_sla"] = j_sla
        return res

    def compute_slack_and_criticality(self, details: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        O(n + |E|) backward pass computing Latest Finish Time (LFT), Total Float (TF >= 0),
        and smooth critical-path responsibility weight gamma_crit in (0, 1].
        """
        n = self.n_tasks
        order = details["order"]
        vm_assign = details["vm_assign"]
        st = details["st"]
        ft = details["ft"]
        c_max = details["makespan"]

        if self.per_wf_deadlines is None:
            target_bound = max(c_max, self.deadline) if c_max <= self.deadline else c_max
            lft = np.full(n, target_bound, dtype=np.float64)
        else:
            lft = np.zeros(n, dtype=np.float64)
            for wid, d_abs in self.per_wf_deadlines.items():
                mask_w = self.dag.task_wf_id == wid
                cw = float(np.max(ft[mask_w]))
                lft[mask_w] = cw if cw > d_abs else d_abs

        succ_ptr, succ_idx, succ_vol = self.dag.succ_ptr, self.dag.succ_idx, self.dag.succ_vol
        bw = self.pool["bandwidth"]
        lat = self.pool["latency"]

        for idx in range(n - 1, -1, -1):
            u = int(order[idx])
            ku = int(vm_assign[u])
            s0, s1 = int(succ_ptr[u]), int(succ_ptr[u + 1])
            for ptr in range(s0, s1):
                v = int(succ_idx[ptr])
                kv = int(vm_assign[v])
                tt = 0.0
                if ku != kv and succ_vol[ptr] > 0.0:
                    tt = lat[ku, kv] + succ_vol[ptr] / bw[ku, kv]
                cand = st[v] - tt
                if cand < lft[u]:
                    lft[u] = cand

        tf = np.maximum(0.0, lft - ft)
        scale = max(0.07 * self.deadline, 1e-6)
        gamma_crit = np.exp(-tf / scale)
        return lft, tf, gamma_crit

    def evaluate_stochastic_robustness(
        self,
        order: np.ndarray,
        vm_assign: np.ndarray,
        n_mc: int = 50,
        sigma_cpu: float = 0.15,
        bw_jitter: float = 0.15,
        seed: int = 999,
    ) -> dict:
        """
        Monte-Carlo evaluation under stochastic cloud runtime stragglers & network bandwidth jitter
        (uncounted post-deployment verification of schedule reliability).
        """
        rng = np.random.default_rng(seed)
        feas_cnt = 0
        costs, energies, makespans, j_slas = [], [], [], []
        for _ in range(n_mc):
            # Log-normal CPU speed disturbance (stragglers slow down execution when mult < 1)
            spd_noise = np.exp(rng.normal(-0.5 * sigma_cpu**2, sigma_cpu, size=self.n_tasks))
            bw_scale = float(np.clip(rng.normal(1.0, bw_jitter), 0.55, 1.35))
            sim = self._simulate(
                order,
                vm_assign,
                count_eval=False,
                return_details=False,
                speed_noise=spd_noise,
                bw_scale=bw_scale,
            )
            feas_cnt += int(sim["feasible"])
            costs.append(sim["cost"])
            energies.append(sim["energy_kj"])
            makespans.append(sim["makespan"])
            pj = self.w_cost * (sim["cost"] / self.C_heft) + self.w_energy * (sim["energy_kj"] / self.E_heft)
            j_slas.append(pj + self.sla_penalty_weight * sim["cv"])
        return {
            "mc_sla_rate": 100.0 * feas_cnt / float(n_mc),
            "mc_cost_mean": float(np.mean(costs)),
            "mc_energy_mean": float(np.mean(energies)),
            "mc_makespan_mean": float(np.mean(makespans)),
            "mc_j_sla_mean": float(np.mean(j_slas)),
        }


# ==============================================================================
# Scenario Builders (1: Cloud Workflows, 2: Cloud-Edge Offloading, 3: Dynamic)
# ==============================================================================

def make_cloud_workflow_env(
    wf_name: str,
    deadline_factor: float = 1.25,
    dax_dir: str = DEFAULT_DAX_DIR,
    instances_per_tier: int = 3,
) -> BaseDAGSchedulingEnv:
    """Scenario 1: Heterogeneous IaaS Cloud Scientific Workflow Scheduling (Pegasus DAX)."""
    xml_path = os.path.join(dax_dir, f"{wf_name}.xml")
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"Missing Pegasus DAX file: {xml_path}")
    dag = load_pegasus_dax(xml_path, name=wf_name)
    pool = build_cloud_resource_pool(instances_per_tier=instances_per_tier)
    return BaseDAGSchedulingEnv(dag=dag, pool=pool, deadline_factor=deadline_factor)


def make_cloud_edge_dag_env(
    app_name: str = "AutonomousDriving_80",
    deadline_factor: float = 1.25,
) -> BaseDAGSchedulingEnv:
    """
    Scenario 2: Collaborative 3-Tier Cloud-Edge Microservice & AI-Inference DAG Offloading.
    Constructs reproducible, domain-authentic multi-stage edge-cloud application DAGs with
    sensor affinity (Device/Edge) and heavy model-fusion memory constraints (Edge/Cloud).
    """
    pool = build_cloud_edge_pool()
    K = int(pool["K"])
    tiers = pool["tier"]

    configs = {
        "AutonomousDriving_80": (80, 101, "perception_fusion"),
        "VideoAnalytics_100":   (100, 202, "multi_stream"),
        "SmartFactory_IIoT_120": (120, 303, "iiot_control"),
    }
    if app_name not in configs:
        raise ValueError(f"Unknown Cloud-Edge DAG application: {app_name}")
    n_tasks, seed_topo, archetype = configs[app_name]
    rng = np.random.default_rng(seed_topo)

    # Structured multi-stage pipeline: Entry sensors -> Feature extraction -> Parallel DNN branches -> Fusion -> Actuation
    stage_Ratios = [0.08, 0.22, 0.36, 0.24, 0.10]
    counts = [max(2, int(round(r * n_tasks))) for r in stage_Ratios]
    counts[2] += n_tasks - sum(counts)
    stages = []
    cur = 0
    for c in counts:
        stages.append(np.arange(cur, cur + c, dtype=np.int32))
        cur += c

    runtimes = np.zeros(n_tasks, dtype=np.float64)
    allowed = np.ones((n_tasks, K), dtype=bool)
    edges: list[tuple[int, int, float]] = []

    for s_idx, nodes in enumerate(stages):
        for u in nodes:
            if s_idx == 0:
                # Sensor capture / preprocessing: must execute on IoT Device (tier 0) or local MEC Edge (tier 1)
                runtimes[u] = float(rng.uniform(2.5, 6.5))
                allowed[u, tiers == 2] = False
            elif s_idx == 1:
                # Early feature extraction / ROI cropping
                runtimes[u] = float(rng.uniform(5.0, 14.0))
            elif s_idx == 2:
                # Heavy parallel backbone / multi-modal inference (some require >= MEC/Cloud memory, no tiny IoT device)
                runtimes[u] = float(rng.uniform(10.0, 28.0))
                if rng.random() < 0.70:
                    allowed[u, tiers == 0] = False
            elif s_idx == 3:
                # Cross-modal fusion / temporal tracking (memory intensive -> Edge or Cloud only)
                runtimes[u] = float(rng.uniform(8.0, 22.0))
                allowed[u, tiers == 0] = False
            else:
                # Final decision / edge actuation sink (prefers Edge/Device low latency, allowed on Edge or Device)
                runtimes[u] = float(rng.uniform(2.0, 5.5))
                if archetype == "perception_fusion":
                    allowed[u, tiers == 2] = False

    # Connect stages with realistic feature-map / tensor volumes (MB)
    for s_idx in range(len(stages) - 1):
        src_nodes = stages[s_idx]
        dst_nodes = stages[s_idx + 1]
        for v in dst_nodes:
            deg = int(rng.integers(1, min(4, len(src_nodes)) + 1))
            parents = rng.choice(src_nodes, size=deg, replace=False)
            for p in parents:
                if s_idx == 0:
                    vol = float(rng.uniform(8.0, 28.0))   # Raw camera/LiDAR frames (heavy if sent over WAN!)
                elif s_idx == 1:
                    vol = float(rng.uniform(4.0, 18.0))   # Intermediate feature tensors
                elif s_idx == 2:
                    vol = float(rng.uniform(2.0, 10.0))   # Compressed embeddings
                else:
                    vol = float(rng.uniform(0.5, 3.5))    # Fused state vectors
                edges.append((int(p), int(v), vol))
        # Ensure every src node connects to at least one dst node
        connected_src = {e[0] for e in edges if e[0] in src_nodes}
        for p in src_nodes:
            if int(p) not in connected_src:
                v = int(rng.choice(dst_nodes))
                edges.append((int(p), v, float(rng.uniform(3.0, 12.0))))

    dag = DAGStructure(name=app_name, runtimes=runtimes, edges=edges, allowed_mask=allowed)
    return BaseDAGSchedulingEnv(dag=dag, pool=pool, deadline_factor=deadline_factor)


def make_dynamic_multi_workflow_env(
    wf_specs: list[tuple[str, float, float]] | None = None,
    dax_dir: str = DEFAULT_DAX_DIR,
) -> BaseDAGSchedulingEnv:
    """
    Scenario 3: Dynamic Multi-Workflow Online Arrival Stream on a Shared Cloud Cluster.
    Multiple heterogeneous workflows arrive at staggered release times `r_w` with individual
    per-workflow SLA deadline factors `df_w`, competing for K = 15 cluster VMs.
    """
    if wf_specs is None:
        # 4 commensurate multi-tenant scientific workflows arriving dynamically (250 tasks total)
        wf_specs = [
            ("Montage_50",     0.0,  1.25),
            ("CyberShake_50",  6.0,  1.25),
            ("Montage_75",    14.0,  1.30),
            ("CyberShake_75", 22.0,  1.30),
        ]
    pool = build_cloud_resource_pool(instances_per_tier=3)

    all_runtimes = []
    all_releases = []
    all_wf_ids = []
    all_edges: list[tuple[int, int, float]] = []
    wf_factors: dict[int, float] = {}

    offset = 0
    for wid, (wname, rel_t, df_w) in enumerate(wf_specs):
        sub_env = make_cloud_workflow_env(wname, deadline_factor=df_w, dax_dir=dax_dir)
        sub_dag = sub_env.dag
        n_sub = sub_dag.n_tasks
        all_runtimes.append(sub_dag.runtimes)
        all_releases.append(np.full(n_sub, float(rel_t), dtype=np.float64))
        all_wf_ids.append(np.full(n_sub, wid, dtype=np.int32))
        for u in range(n_sub):
            for ptr in range(sub_dag.succ_ptr[u], sub_dag.succ_ptr[u + 1]):
                v = int(sub_dag.succ_idx[ptr])
                vol = float(sub_dag.succ_vol[ptr])
                all_edges.append((offset + u, offset + v, vol))
        wf_factors[wid] = float(df_w)
        offset += n_sub

    comb_dag = DAGStructure(
        name="DynamicStream_4WFs",
        runtimes=np.concatenate(all_runtimes),
        edges=all_edges,
        release_times=np.concatenate(all_releases),
        task_wf_id=np.concatenate(all_wf_ids),
    )
    # Calibrate cluster contention HEFT completion time per workflow, then set per-WF SLA = r_w + df_w * (FT_w^HEFT - r_w)
    tmp_env = BaseDAGSchedulingEnv(dag=comb_dag, pool=pool, deadline_factor=1.25)
    h_sim = tmp_env._simulate(tmp_env.heft_order, tmp_env.heft_vms, count_eval=False, return_details=True)
    per_wf_deadlines: dict[int, float] = {}
    for wid, (_, rel_t, df_w) in enumerate(wf_specs):
        mask_w = comb_dag.task_wf_id == wid
        ft_w_heft = float(np.max(h_sim["ft"][mask_w]))
        per_wf_deadlines[wid] = float(rel_t) + float(df_w) * max(ft_w_heft - float(rel_t), 1.0)

    return BaseDAGSchedulingEnv(
        dag=comb_dag,
        pool=pool,
        deadline_factor=1.28,
        per_wf_deadlines=per_wf_deadlines,
    )



def load_wfcommons_json(
    json_path: str,
    pool_vcpus: np.ndarray,
    short_name: str | None = None,
) -> DAGStructure:
    """
    Parse an authentic WfCommons v1.6 scientific execution trace (.json):
      - Extracts empirical `runtimeInSeconds` from `workflow.execution.tasks`
      - Computes parent->child shared intermediate file volume (MB) from `workflow.specification.files`
      - Enforces per-task `coreCount <= vm_vcpu` hardware feasibility constraints when recorded.
    """
    import json

    with open(json_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    spec = doc["workflow"]["specification"]
    exec_block = doc["workflow"]["execution"]

    file_mb: dict[str, float] = {}
    for fobj in spec.get("files", []):
        file_mb[fobj["id"]] = max(float(fobj.get("sizeInBytes", 0.0)), 0.0) / 1e6

    exec_map: dict[str, dict] = {t["id"]: t for t in exec_block.get("tasks", [])}
    spec_tasks = spec["tasks"]
    n = len(spec_tasks)
    K = len(pool_vcpus)

    id_to_idx: dict[str, int] = {}
    runtimes = np.zeros(n, dtype=np.float64)
    allowed = np.ones((n, K), dtype=bool)
    out_files: list[set[str]] = [set() for _ in range(n)]
    in_files: list[set[str]] = [set() for _ in range(n)]

    for idx, st in enumerate(spec_tasks):
        tid = st["id"]
        id_to_idx[tid] = idx
        et_info = exec_map.get(tid, {})
        runtimes[idx] = max(float(et_info.get("runtimeInSeconds", 1.0)), 0.05)
        cores_req = int(et_info.get("coreCount", 0) or 0)
        if cores_req > 0:
            feas = pool_vcpus >= cores_req
            if np.any(feas):
                allowed[idx] = feas
        out_files[idx] = set(st.get("outputFiles", []))
        in_files[idx] = set(st.get("inputFiles", []))

    edges: list[tuple[int, int, float]] = []
    for c_idx, st in enumerate(spec_tasks):
        c_ins = in_files[c_idx]
        for pid in st.get("parents", []):
            if pid not in id_to_idx:
                continue
            p_idx = id_to_idx[pid]
            shared = out_files[p_idx].intersection(c_ins)
            vol_mb = sum(file_mb.get(fid, 0.0) for fid in shared)
            edges.append((p_idx, c_idx, vol_mb))

    wname = short_name or os.path.splitext(os.path.basename(json_path))[0]
    return DAGStructure(name=wname, runtimes=runtimes, edges=edges, allowed_mask=allowed)


def make_wfcommons_env(
    instance_id: str,
    deadline_factor: float = 1.25,
    wfc_dir: str = DEFAULT_WFC_DIR,
    short_name: str | None = None,
) -> BaseDAGSchedulingEnv:
    """Construct SLA-Constrained Cloud Scheduling Environment for a WfCommons real trace."""
    json_path = os.path.join(wfc_dir, f"{instance_id}.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"WfCommons trace not found: {json_path}")
    pool = build_cloud_resource_pool(instances_per_tier=3)
    dag = load_wfcommons_json(json_path, pool_vcpus=pool["vcpu"], short_name=short_name or instance_id)
    return BaseDAGSchedulingEnv(dag=dag, pool=pool, deadline_factor=deadline_factor)
