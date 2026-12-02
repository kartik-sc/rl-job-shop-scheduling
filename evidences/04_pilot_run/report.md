# Protocol 67b059fc results

- protocol: `configs/pilot.toml` sha256 `67b059fc8f504ffb3ff16d70e69bb528cdf27b04fb83d7447d5d9d5423670fef`
- regimes: medium; train seeds [0, 1]; test: 15 instances x 5 seeds
- budgets: blind 200,000 steps, full 200,000 steps
- unit of analysis: the test instance (seeds and training seeds averaged first); CIs are 95% bootstrap over instances; p-values are Wilcoxon signed-rank over instances, Holm-adjusted across every row of the paired table.
- regenerate: `python -m backend.evaluation.figures --protocol configs/pilot.toml`

## Training: mean of the last 10 rollouts per run

| mode | regime | seed | steps | budget | minutes | reward | episode_length |
| --- | --- | --- | --- | --- | --- | --- | --- |
| blind | medium | 0 | 204800 | 200000 | 2.3 | -47.54 | 226.1 |
| blind | medium | 1 | 204800 | 200000 | 2.3 | -47.07 | 225.3 |
| full | medium | 0 | 204800 | 200000 | 2.3 | -39.45 | 1115 |
| full | medium | 1 | 204800 | 200000 | 2.3 | -40.81 | 1181 |

## Threshold + SPT: chosen τ

| regime | tau | tuning gap | at grid edge |
| --- | --- | --- | --- |
| medium | 0.2 | 0.3666 | False |

## PPO: chosen checkpoint per run

| mode | regime | seed | chosen | tuning gap | final gap |
| --- | --- | --- | --- | --- | --- |
| blind | medium | s0 | step_50000 | 0.8723 | 0.9256 |
| blind | medium | s1 | final | 0.9431 | 0.9431 |
| full | medium | s0 | step_100000 | 0.8454 | 0.9458 |
| full | medium | s1 | step_50000 | 0.8457 | 0.8955 |

## Test summary (all sizes)

| policy | regime | instances | gap_mean | gap_lo | gap_hi | breakdown_rate_mean | breakdown_rate_lo | breakdown_rate_hi | maintenance_share_mean | maintenance_share_lo | maintenance_share_hi | makespan_mean | variant_sd_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| threshold_spt | medium | 15 | 0.4604 | 0.4184 | 0.5012 | 0.1481 | 0.1244 | 0.1719 | 0.04811 | 0.0456 | 0.05064 | 1936 |  |
| full_ppo | medium | 15 | 0.9443 | 0.9074 | 0.9842 | 2.114 | 1.98 | 2.241 | 0.06244 | 0.05333 | 0.07097 | 2574 | 0.0943 |
| fifo | medium | 15 | 1.024 | 0.9743 | 1.077 | 4.073 | 3.867 | 4.264 | 0 | 0 | 0 | 2681 |  |
| spt | medium | 15 | 1.077 | 1.023 | 1.133 | 4.083 | 3.902 | 4.252 | 0 | 0 | 0 | 2751 |  |
| blind_ppo | medium | 15 | 1.13 | 1.084 | 1.175 | 4.042 | 3.851 | 4.22 | 0 | 0 | 0 | 2820 | 0.0246 |
| lpt | medium | 15 | 1.254 | 1.178 | 1.33 | 4.05 | 3.852 | 4.237 | 0 | 0 | 0 | 2988 |  |

## Test summary by instance size

| policy | regime | size | instances | gap_mean | gap_lo | gap_hi | breakdown_rate_mean | breakdown_rate_lo | breakdown_rate_hi | maintenance_share_mean | maintenance_share_lo | maintenance_share_hi | makespan_mean | variant_sd_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| threshold_spt | medium | 15x15 | 5 | 0.3819 | 0.3325 | 0.4313 | 0.1244 | 0.08889 | 0.16 | 0.04255 | 0.04026 | 0.04489 | 1714 |  |
| full_ppo | medium | 15x15 | 5 | 0.9022 | 0.8524 | 0.9469 | 2.089 | 1.849 | 2.329 | 0.03989 | 0.03318 | 0.04729 | 2358 |  |
| fifo | medium | 15x15 | 5 | 0.9431 | 0.8803 | 1.003 | 3.538 | 3.449 | 3.627 | 0 | 0 | 0 | 2409 |  |
| spt | medium | 15x15 | 5 | 0.9922 | 0.9276 | 1.044 | 3.609 | 3.52 | 3.68 | 0 | 0 | 0 | 2469 |  |
| blind_ppo | medium | 15x15 | 5 | 1.046 | 0.9889 | 1.102 | 3.547 | 3.44 | 3.636 | 0 | 0 | 0 | 2536 |  |
| lpt | medium | 15x15 | 5 | 1.082 | 1.033 | 1.131 | 3.538 | 3.449 | 3.627 | 0 | 0 | 0 | 2581 |  |
| threshold_spt | medium | 20x15 | 10 | 0.4997 | 0.4608 | 0.5374 | 0.16 | 0.1333 | 0.1867 | 0.05089 | 0.049 | 0.053 | 2047 |  |
| full_ppo | medium | 20x15 | 10 | 0.9653 | 0.9199 | 1.017 | 2.127 | 1.97 | 2.27 | 0.07372 | 0.06915 | 0.07808 | 2682 |  |
| fifo | medium | 20x15 | 10 | 1.065 | 1.012 | 1.124 | 4.34 | 4.28 | 4.413 | 0 | 0 | 0 | 2817 |  |
| spt | medium | 20x15 | 10 | 1.12 | 1.057 | 1.184 | 4.32 | 4.273 | 4.373 | 0 | 0 | 0 | 2893 |  |
| blind_ppo | medium | 20x15 | 10 | 1.171 | 1.127 | 1.215 | 4.29 | 4.233 | 4.343 | 0 | 0 | 0 | 2962 |  |
| lpt | medium | 20x15 | 10 | 1.34 | 1.279 | 1.403 | 4.307 | 4.247 | 4.38 | 0 | 0 | 0 | 3192 |  |

## Paired comparisons (a − b; negative = a lower)

| a | b | regime | metric | instances | pairs | mean_difference | lo | hi | wilcoxon_p | a_lower | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_ppo | blind_ppo | medium | gap | 15 | 75 | -0.1852 | -0.23 | -0.1464 | 6.104e-05 | 0.8267 | 0.0005493 |
| full_ppo | blind_ppo | medium | breakdown_rate | 15 | 75 | -1.928 | -2.133 | -1.707 | 0.0006484 | 1 | 0.002471 |
| full_ppo | blind_ppo | medium | maintenance_share | 15 | 75 | 0.06244 | 0.05333 | 0.07097 | 6.104e-05 | 0 | 0.0005493 |
| full_ppo | threshold_spt | medium | gap | 15 | 75 | 0.4838 | 0.4364 | 0.5283 | 6.104e-05 | 0.01333 | 0.0005493 |
| full_ppo | threshold_spt | medium | breakdown_rate | 15 | 75 | 1.966 | 1.827 | 2.097 | 0.0006517 | 0 | 0.002471 |
| full_ppo | threshold_spt | medium | maintenance_share | 15 | 75 | 0.01433 | 0.006883 | 0.02148 | 0.002625 | 0.28 | 0.002625 |
| threshold_spt | spt | medium | gap | 15 | 75 | -0.617 | -0.6714 | -0.5669 | 6.104e-05 | 1 | 0.0005493 |
| threshold_spt | spt | medium | breakdown_rate | 15 | 75 | -3.935 | -4.099 | -3.761 | 0.0006178 | 1 | 0.002471 |
| threshold_spt | spt | medium | maintenance_share | 15 | 75 | 0.04811 | 0.0456 | 0.05064 | 6.104e-05 | 0 | 0.0005493 |

## Figures

![training_reward](figures/training_reward.png)
![training_episode_length](figures/training_episode_length.png)
![diagnostics_medium](figures/diagnostics_medium.png)
![selection_tau](figures/selection_tau.png)
![selection_checkpoints](figures/selection_checkpoints.png)
![test_gap](figures/test_gap.png)
![test_breakdown_rate](figures/test_breakdown_rate.png)
![test_maintenance_share](figures/test_maintenance_share.png)
![test_by_size](figures/test_by_size.png)
![test_per_instance](figures/test_per_instance.png)
![paired](figures/paired.png)
