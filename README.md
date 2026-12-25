# SA-DRL: Slack-Aware Deep Reinforcement Learning for Deadline-Constrained Workflow Scheduling in Cloud–Edge Systems

Official implementation, benchmark workflows, 30-seed experimental archive, and figure/statistics reproduction suite for:

> **Slack-aware deep reinforcement learning for deadline-constrained workflow scheduling in cloud–edge systems**  
> Fei Xue, Hengxiang Geng*  
> School of Computer Science and Artificial Intelligence, Beijing Wuzi University, Beijing 101149, China  
> Contact: `25311081200023@bwu.edu.cn`

---

## Overview

**SA-DRL** exploits post-schedule timing structure at workflow joins to jointly minimize monetary rental cost and energy consumption under strict SLA deadlines across heterogeneous cloud and cloud–edge resource pools:

1. **Per-assignment cost and energy decomposition**: Separates billed lease extensions from active execution on already-leased idle intervals inside a constrained MDP formulation.
2. **Local-slack credit assignment and adaptive deadline feedback**: Uses immediate successor start times in complete schedules to weight delay penalties across critical versus delay-tolerant branches, paired with dual Lagrangian penalty updates.
3. **Evolutionary idle-interval consolidation with elite imitation**: Reassigns tasks with positive local slack into billed idle intervals on leased nodes with full queue rebuilding, feeding discovered feasible elites back into a masked self-attention policy with scale-free relative candidate features.

---

## Repository Structure

```text
SA-DRL/
├── src/
│   ├── environments.py         # Cloud, cloud-edge, staggered multi-workflow, & stochastic simulators
│   ├── pd_ceac.py              # SA-DRL core (slack credit, dual updates, lease consolidation, imitation)
│   ├── baselines_sched.py      # HEFT, MOHEFT, and ablation variants
│   ├── opensource_baselines.py # Baseline primitives (HOPS, ACT4JS, SPN-CWS, GATES)
│   ├── gpu_algorithms.py       # PyTorch implementations and multi-workflow pretraining
│   └── revised_algorithms.py   # Audited baseline implementations (GATES/HOPS/ACT4JS) & controlled ablations
├── scripts/
│   └── run_demo.py             # CLI runner for per-instance benchmarks across all six methods
├── docs/
│   └── EXTENDED_RESULTS.md     # Full per-workload mean ± SD tables (Tables E1–E5)
├── analysis/
│   ├── records.json.gz         # Complete 30-seed experimental archive (all 24 scenarios, zero-shot, noise, ablations)
│   ├── recompute.py            # Recomputes all reported means, ranks, Friedman/Holm, and Wilcoxon tests
│   ├── paired_results.csv      # Seed-paired bootstrap intervals & Holm-adjusted Wilcoxon tests
│   ├── reassignment_counts.csv # Local idle-interval search telemetry counts
│   └── snapshot_sensitivity.csv# GATES snapshot resolution sensitivity (90 paired CPU runs)
├── figures/
│   ├── draw_experiments.py     # Regenerates all experimental figures from figure_data.json
│   ├── figure_data.json        # Structured plotting dataset
│   └── fig*.pdf                # Vector manuscript figures
├── data/
│   ├── pegasus/                # Pegasus DAX (.xml) scientific workflows (24 to 1,000 tasks)
│   └── wfcommons/              # WfCommons v1.6 JSON workflow traces (Cycles, BWA, Varloc)
├── requirements.txt
└── LICENSE
```

> **Note on internal naming**: In archived raw logs (`analysis/records.json.gz`) and internal function names (`pd_ceac.py`, `run_pdeac_gpu`), SA-DRL retains its development identifier `PD-EAC` for bit-for-bit traceability with the archived experiment records.

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run SA-DRL and Baselines on a Benchmark Scenario

List all built-in scenarios:

```bash
python scripts/run_demo.py --list
```

Run SA-DRL and all five baselines (MOHEFT, HOPS, ACT4JS, SPN-CWS, GATES) on `Montage_25` with seed `2041`:

```bash
python scripts/run_demo.py --scenario Montage_25 --seed 2041 --evals 240
```

Run SA-DRL on the 80-task cloud–edge autonomous driving workflow or staggered 4-workflow stream:

```bash
python scripts/run_demo.py --scenario AutonomousDriving_80 --seed 2041 --methods MOHEFT GATES SA-DRL
python scripts/run_demo.py --scenario DynamicStream_4WFs --seed 2041 --methods MOHEFT GATES SA-DRL
```

### 3. Reproduce All Paper Statistics & Figures from the Archived 30-Seed Records

Recompute every reported table value, Friedman–Iman–Davenport test, Holm-adjusted rank comparison, and 40,000-resample paired bootstrap confidence interval:

```bash
python analysis/recompute.py
```

Regenerate experimental vector figures (`fig3_training.pdf`–`fig6_ablation.pdf`, `figS1_cost.pdf`, `figS2_runtime.pdf`):

```bash
python figures/draw_experiments.py
```

---

## Citation

If you use this code or benchmark setup in your research, please cite:

```bibtex
@article{xue2026sadrl,
  title   = {Slack-aware deep reinforcement learning for deadline-constrained workflow scheduling in cloud--edge systems},
  author  = {Xue, Fei and Geng, Hengxiang},
  journal = {Expert Systems},
  year    = {2026},
  note    = {Submitted manuscript; code and data available at https://github.com/Genhenx/SA-DRL}
}
```

## License

This project is released under the [MIT License](LICENSE). Benchmark workflow instances originate from the public Pegasus Workflow Gallery and WfCommons repositories under their respective open licenses.
