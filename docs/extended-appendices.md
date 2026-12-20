# Extended Experimental Notes

These notes supplement the simulator and figures with failure cases, baseline implementation details, per-seed results, the stress tier, and capacity-mismatch comparisons; they do not change the main conclusions.

## Affinity failure case (one of the safety valves of the SLO feasibility check)

Under low load, the Affinity configuration reaches an actual violation rate of 62.09% (55.68% on the decision basis) and a p95 completion latency of 12,221.7 s, while its energy of 8,792 kWh is exactly the same as Min-Comp (both are fully active, with no sleeping).

The root cause is that, when no affinity candidate exists, the scheduler falls back to the lowest-numbered worker, and requests for the same model are always affinitized to the same worker, so the load concentrates on very few workers. What is missing is exactly the SLO feasibility check in the SLEEP-DM scheduling layer (the SLO feasibility check formula). If that check were applied, the queue of the concentrated worker would already be infeasible, requests would be assigned to other workers, and the load concentration would not happen.

Together with the ablation table, this case shows the following: the feasibility check does not trigger when the guaranteed capacity is sufficient, but it acts as a safety valve that prevents violations from running out of control when the placement policy is flawed. A second class of evidence (guaranteed capacity below the burst load) is given in the capacity-mismatch note below.

## Implementation basis of diffusion-serving system baselines

MixFusion, TetriServe, and GF-DiT are real cluster-deployed systems and cannot be run as-is in our simulation framework. We build simulation-level equivalent implementations following their published algorithm descriptions: all three are fully active deployments, and at simulation granularity their scheduling semantics are equivalent to "placing a request on the worker with the earliest expected completion time"; patch-level parallelism, step-level sequence parallelism, and elastic parallelism allocation are each mapped to execution-time scaling.

Based on the values reported by these systems, we conservatively take 1.2×, 1.3×, and 1.4× respectively: MixFusion reports a 30.1% improvement in SLO satisfaction, TetriServe reports a 32% improvement in the compliance rate, and GF-DiT reports a 6.01× throughput improvement that includes parallelism-scaling effects, so only 1.4× is taken as the per-request speedup.

The accounting shortens only the execution timeline; energy is charged on the actual execution time, on the same basis as SLEEP-DM. Scheduling, communication, and batch-fusion overheads are not modeled, so the latency gains are an idealized upper bound. This configuration group bounds the reachable range of the "shorten execution time only" approach and is not an engineering feasibility comparison; the values are in the comparison table.

## Multi-seed reproduction details

Each of the three load tiers is run with 3 independent seeds (7, 42, 2026). The summary table aggregates SLEEP-DM and the baselines that determine the main conclusions; the per-seed values are as follows (energy in kWh; actual violation rate in %):

- SLEEP-DM: low 1,362/1,362/1,362, 0.90/0.91/0.90; medium 3,322/3,322/3,322, 1.41/1.44/1.40; high 7,241/7,241/7,241, 1.67/1.66/1.67.
- FCFS+sleep (K=3): low 1,402/1,402/1,402, 4.62/4.63/4.68; medium 3,622/3,622/3,621, 5.03/5.03/5.01; high 8,157/8,161/8,157, 5.18/5.20/5.15.
- DVFS+Sleep (K=3): low 1,336/1,336/1,336, 5.66/5.65/5.66; medium 3,376/3,377/3,377, 6.04/6.05/6.07; high 7,551/7,552/7,551, 6.29/6.28/6.27.
- Min-Comp (fully active reference): low 8,792/8,792/8,791, 1.29/1.31/1.30; medium 9,700/9,698/9,698, 1.19/1.15/1.17; high 11,500/11,497/11,500, 1.06/1.01/1.07.

Conclusion: SLEEP-DM energy is identical to the last digit across seeds, and its actual violation rate varies by no more than 0.04 percentage points. At low load the compliant sleep baseline stays compliant across all seeds; at medium and high load the naive sleep baselines exceed the limit under all three seeds. DVFS+Sleep uses less energy but exceeds the limit under all three seeds.

## Stress tier (12.12% compute duty cycle)

The stress tier uses 256 GPUs with the request stream amplified by 80×, a compute duty cycle of U_SM=12.12% (1.72× production), and a guaranteed allocation ratio R_alloc=75%. To control simulation cost, the request stream is truncated to the first 400,000 entries (a window of about 4.3 days); U_SM is invariant to window length, so the truncation does not change the definition.

Results: SLEEP-DM 2,079 kWh/1.32%, Min-Comp 2,481/1.14%, FCFS 2,629/16.08%; the naive sleep baselines FCFS+sleep and Elastic-FCFS 2,303/8.69%, DVFS+Sleep 2,111/12.79%; execution-acceleration methods 2,509–2,531/0.21%–0.39%.

Among compliant configurations, SLEEP-DM still has the lowest energy: it saves 20.9% relative to fully active FCFS and 16.2% relative to compliant Min-Comp, while the upper-bound attainment rate drops to 40.1% (the reducible share of the baseline is 52.1%). However, the mechanism has degenerated into static downsizing: at m_a=75% only 64 workers are allowed to sleep, and there are only 3 wake-ups in the whole run; the 16.2% saving is unrelated to caching (Min-Comp differs by only 0.08% between K=3 and K=1) and comes mainly from these 64 workers sleeping for long periods (about 9.4% of N·T), which is equivalent to reducing the always-on fleet from 256 to 192, so the marginal role of online scheduling is limited.

All naive sleep baselines exceed the limit in this tier; execution-acceleration methods have lower violation rates but about 20% higher energy, which again shows that acceleration and sleeping act on different quantities. Across the four tiers (0.76%, 3.04%, 7.66%, 12.12%), the headroom from supply-side shrinking narrows monotonically with U_SM and degenerates into static downsizing as it approaches 12%; 12.12% is 1.72× production, so this conclusion is an extrapolation.

## Capacity mismatch (the second safety valve of the SLO feasibility check)

At the main operating point, where the guaranteed capacity is sufficient, disabling the SLO feasibility check has almost no effect on the results, because feasible candidates are plentiful and the check changes no decision. The scenario in this section is a guaranteed capacity below the burst load: the test uses the in-matrix scale 6%×64 (N=64, compute duty cycle 3.02%) and compares enabling and disabling the feasibility check under three levels of guaranteed capacity.

| m_a ratio | m_a (workers) | Check on: energy | Check on: decision violations | Check on: actual violations | Check off: energy | Check off: decision violations | Check off: actual violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.5% | 8 | 610 | 1.46 | 10.23 | 578 | 66.84 | **69.24** |
| 18.75% | 12 | 719 | 1.00 | 7.03 | 705 | 32.00 | **34.51** |
| 25% | 16 | 839 | 0.52 | **3.31** | 834 | 5.83 | **8.40** |

(K=3, SLO=110 s; energy in kWh, violation rates in %.)

Three conclusions. First, disabling the check reduces energy by only 0.6%–5.3%, but the actual violation rate rises to 8.40%–69.24%, which is 2.5–6.8× the value with the check; the mechanism buys an order-of-magnitude reduction in the violation rate at a very small energy cost. Second, there is a critical tier (m_a=25%): with the check on, the actual violation rate is 3.31% and compliant; with the check off, it rises to 8.40% and exceeds the limit. Here the feasibility check is not an optimization but the line between compliant and non-compliant. Third, with the check off the number of wake-ups is 0 (no candidate is ever rejected, so no wake-up fallback is needed), which shows that the low violation rate of the "no check" configuration comes not from better placement but from the fact that it never triggers the wake-up path; its cost is the direct accumulation of long queues.

Together with the affinity failure case above, this comparison shows that the value of the SLO feasibility check lies not in improving the metrics at the main operating point, but in preventing violations from running out of control when the capacity is mismatched or the placement policy is flawed. It is a safety valve for the violation-rate constraint, not a performance optimization.
