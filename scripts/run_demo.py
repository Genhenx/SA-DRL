#!/usr/bin/env python
"""Runnable CLI entry point for SA-DRL and baseline schedulers on all 24 paper scenarios."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Avoid broken optional transformers hook when importing torch_geometric.nn.GATConv
sys.modules.setdefault("transformers", None)

from environments import (  # noqa: E402
    make_cloud_workflow_env,
    make_wfcommons_env,
    make_cloud_edge_dag_env,
    make_dynamic_multi_workflow_env,
)
from baselines_sched import run_moheft  # noqa: E402
from gpu_algorithms import run_pdeac_gpu, run_spncws_gpu  # noqa: E402
from revised_algorithms import (  # noqa: E402
    run_gates_gpu_fixed,
    run_hops_gpu_fixed,
    run_act4js_gpu_fixed,
)

PEGASUS_16 = [
    "Montage_25", "CyberShake_30", "Epigenomics_24", "Inspiral_30", "Sipht_30",
    "Montage_50", "CyberShake_50", "Epigenomics_46", "Inspiral_50", "Sipht_60",
    "Montage_100", "CyberShake_100", "Epigenomics_100", "Inspiral_100", "Sipht_100",
    "Montage_250",
]

WFCOMMONS_4 = {
    "WfC_Cycles_67": "cycles-chameleon-1l-1c-9p-001",
    "WfC_BWA_104": "bwa-chameleon-small-001",
    "WfC_Varloc_271": "varlociraptor_disco_1pct_12scatter",
    "WfC_Cycles_331": "cycles-chameleon-5l-1c-9p-001",
}

CLOUD_EDGE_3 = [
    "AutonomousDriving_80",
    "VideoAnalytics_100",
    "SmartFactory_IIoT_120",
]

ALL_SCENARIOS = PEGASUS_16 + list(WFCOMMONS_4.keys()) + CLOUD_EDGE_3 + ["DynamicStream_4WFs"]


def build_env(scenario: str, deadline_factor: float):
    if scenario in PEGASUS_16:
        return make_cloud_workflow_env(scenario, deadline_factor=deadline_factor)
    if scenario in WFCOMMONS_4:
        return make_wfcommons_env(WFCOMMONS_4[scenario], deadline_factor=deadline_factor, short_name=scenario)
    if scenario in CLOUD_EDGE_3:
        return make_cloud_edge_dag_env(scenario, deadline_factor=deadline_factor)
    if scenario == "DynamicStream_4WFs":
        return make_dynamic_multi_workflow_env()
    raise SystemExit(f"Unknown scenario '{scenario}'. Run with --list to see valid IDs.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SA-DRL and baselines on a benchmark scenario.")
    parser.add_argument("--scenario", type=str, default="Montage_25", help="Scenario ID (use --list to inspect all 24)")
    parser.add_argument("--seed", type=int, default=2041, help="Random seed (paper uses 2000 + 41*r for r=1..30)")
    parser.add_argument("--evals", type=int, default=240, help="Schedule evaluation budget for learning methods")
    parser.add_argument("--deadline-factor", type=float, default=1.25, help="Deadline factor alpha_d (default 1.25)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution instead of GPU")
    parser.add_argument("--methods", nargs="+", default=["MOHEFT", "HOPS", "ACT4JS", "SPN-CWS", "GATES", "SA-DRL"])
    parser.add_argument("--list", action="store_true", help="List all 24 paper scenarios and exit")
    args = parser.parse_args()

    if args.list:
        for idx, sid in enumerate(ALL_SCENARIOS, 1):
            print(f"{idx:2d}. {sid}")
        return

    env = build_env(args.scenario, args.deadline_factor)
    prefer_gpu = not args.cpu
    print(f"Scenario: {args.scenario} (tasks={env.dag.n_tasks}, nodes={env.K}, deadline={env.deadline:.2f}s) | seed={args.seed} | evals={args.evals}")
    print("-" * 82)
    print(f"{'Method':12s} | {'J_SLA':>8s} | {'Cost ($)':>9s} | {'Energy (kJ)':>11s} | {'Feasible':>8s} | {'Time (s)':>8s}")
    print("-" * 82)

    runners = {
        "MOHEFT": lambda: run_moheft(env, beam_width=30),
        "HOPS": lambda: run_hops_gpu_fixed(env, max_evals=args.evals, seed=args.seed, prefer_gpu=prefer_gpu),
        "ACT4JS": lambda: run_act4js_gpu_fixed(env, max_evals=args.evals, seed=args.seed, prefer_gpu=prefer_gpu),
        "SPN-CWS": lambda: run_spncws_gpu(env, max_evals=args.evals, seed=args.seed, prefer_gpu=prefer_gpu),
        "GATES": lambda: run_gates_gpu_fixed(env, max_evals=args.evals, seed=args.seed, prefer_gpu=prefer_gpu),
        "SA-DRL": lambda: run_pdeac_gpu(env, max_evals=args.evals, seed=args.seed, prefer_gpu=prefer_gpu),
    }

    for name in args.methods:
        if name not in runners:
            raise SystemExit(f"Unknown method '{name}'. Valid choices: {list(runners)}")
        env.reset_eval_count()
        t0 = time.perf_counter()
        res = runners[name]()
        dt = res.get("wall_sec", time.perf_counter() - t0)
        print(
            f"{name:12s} | {res['j_sla']:8.4f} | {res['cost']:9.2f} | "
            f"{res['energy_kj']:11.2f} | {str(bool(res['feasible'])):>8s} | {dt:8.2f}"
        )


if __name__ == "__main__":
    main()
