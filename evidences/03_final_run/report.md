# Protocol 8434c2a4 results

- protocol: `configs/protocol.toml` sha256 `8434c2a46f046cc845cf4465dfe96a455cd91fca29535c189ddfc96ab418e0db`
- regimes: low, medium, high; train seeds [0, 1, 2]; test: 15 instances x 10 seeds
- budgets: blind 2,000,000 steps, full 16,000,000 steps
- unit of analysis: the test instance (seeds and training seeds averaged first); CIs are 95% bootstrap over instances; p-values are Wilcoxon signed-rank over instances, Holm-adjusted across every row of the paired table.
- regenerate: `python -m backend.evaluation.figures --protocol configs/protocol.toml`

## Training: mean of the last 10 rollouts per run

| mode | regime | seed | steps | budget | minutes | reward | breakdowns | maintenances | episode_length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| blind | high | 0 | 2007040 | 2000000 | 18.6 | -66.14 | 10.12 | 0 | 233.6 |
| blind | high | 1 | 2007040 | 2000000 | 19 | -66.45 | 10.14 | 0 | 232.2 |
| blind | high | 2 | 2007040 | 2000000 | 19.4 | -65.82 | 10.2 | 0 | 234.1 |
| blind | low | 0 | 2007040 | 2000000 | 17.4 | -35.12 | 0.709 | 0 | 216.9 |
| blind | low | 1 | 2007040 | 2000000 | 17.4 | -35.02 | 0.735 | 0 | 218.9 |
| blind | low | 2 | 2007040 | 2000000 | 17.4 | -34.8 | 0.762 | 0 | 218.1 |
| blind | medium | 0 | 2007040 | 2000000 | 17.7 | -48.46 | 3.693 | 0 | 236.2 |
| blind | medium | 1 | 2007040 | 2000000 | 17.8 | -48.22 | 3.668 | 0 | 234.4 |
| blind | medium | 2 | 2007040 | 2000000 | 17.6 | -47.96 | 3.695 | 0 | 233.9 |
| full | high | 0 | 16007168 | 16000000 | 147 | -49.9 | 3.079 | 53.54 | 416.5 |
| full | high | 1 | 16007168 | 16000000 | 147.9 | -51.81 | 3.075 | 53.39 | 448.1 |
| full | high | 2 | 16007168 | 16000000 | 150.5 | -50.24 | 2.918 | 53.63 | 425.1 |
| full | low | 0 | 16007168 | 16000000 | 152.8 | -32.51 | 0.043 | 41.09 | 385.6 |
| full | low | 1 | 16007168 | 16000000 | 152.9 | -32.68 | 0.042 | 41.49 | 388.8 |
| full | low | 2 | 16007168 | 16000000 | 137.1 | -32.44 | 0.029 | 41.49 | 377.9 |
| full | medium | 0 | 16007168 | 16000000 | 146.6 | -35.7 | 0.467 | 43.99 | 397 |
| full | medium | 1 | 16007168 | 16000000 | 146.7 | -36.22 | 0.433 | 45.54 | 398.5 |
| full | medium | 2 | 16007168 | 16000000 | 147.3 | -36.61 | 0.497 | 44.03 | 397.9 |

## Threshold + SPT: chosen τ

| regime | tau | tuning gap | at grid edge |
| --- | --- | --- | --- |
| low | 0.4 | 0.2779 | False |
| medium | 0.2 | 0.3666 | False |
| high | 0.1 | 0.8523 | False |

## PPO: chosen checkpoint per run

| mode | regime | seed | chosen | tuning gap | final gap |
| --- | --- | --- | --- | --- | --- |
| blind | low | s0 | step_1800000 | 0.318 | 0.3796 |
| blind | low | s1 | step_1800000 | 0.3423 | 0.362 |
| blind | low | s2 | step_1000000 | 0.329 | 0.3517 |
| blind | medium | s0 | final | 0.8496 | 0.8496 |
| blind | medium | s1 | step_600000 | 0.8818 | 0.9198 |
| blind | medium | s2 | step_1200000 | 0.8852 | 0.9473 |
| blind | high | s0 | final | 1.785 | 1.785 |
| blind | high | s1 | step_1600000 | 1.79 | 1.839 |
| blind | high | s2 | step_1600000 | 1.805 | 1.87 |
| full | low | s0 | step_14400000 | 0.3056 | 0.3182 |
| full | low | s1 | step_16000000 | 0.3153 | 0.3189 |
| full | low | s2 | final | 0.2802 | 0.2802 |
| full | medium | s0 | step_12800000 | 0.501 | 0.514 |
| full | medium | s1 | step_6400000 | 0.4937 | 0.5008 |
| full | medium | s2 | step_14400000 | 0.4753 | 0.5101 |
| full | high | s0 | final | 1.129 | 1.129 |
| full | high | s1 | step_12800000 | 1.176 | 1.27 |
| full | high | s2 | step_8000000 | 1.117 | 1.189 |

## Test summary (all sizes)

| policy | regime | instances | gap_mean | gap_lo | gap_hi | breakdown_rate_mean | breakdown_rate_lo | breakdown_rate_hi | maintenance_share_mean | maintenance_share_lo | maintenance_share_hi | makespan_mean | variant_sd_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| threshold_spt | high | 15 | 0.9205 | 0.8659 | 0.975 | 1.374 | 1.28 | 1.467 | 0.09148 | 0.0883 | 0.09443 | 2545 |  |
| full_ppo | high | 15 | 1.311 | 1.234 | 1.385 | 3.494 | 3.299 | 3.668 | 0.1529 | 0.1514 | 0.1544 | 3064 | 0.01378 |
| fifo | high | 15 | 1.911 | 1.848 | 1.971 | 11.02 | 10.75 | 11.27 | 0 | 0 | 0 | 3856 |  |
| spt | high | 15 | 1.954 | 1.868 | 2.036 | 11.11 | 10.86 | 11.35 | 0 | 0 | 0 | 3915 |  |
| blind_ppo | high | 15 | 2.039 | 1.961 | 2.114 | 11.05 | 10.8 | 11.3 | 0 | 0 | 0 | 4026 | 0.02795 |
| lpt | high | 15 | 2.287 | 2.203 | 2.374 | 11.08 | 10.81 | 11.33 | 0 | 0 | 0 | 4353 |  |
| threshold_spt | low | 15 | 0.3622 | 0.3238 | 0.3988 | 0.05704 | 0.04667 | 0.06815 | 0.01595 | 0.01442 | 0.01745 | 1805 |  |
| full_ppo | low | 15 | 0.5 | 0.4656 | 0.5336 | 0.09407 | 0.06519 | 0.1227 | 0.1833 | 0.1798 | 0.1865 | 1988 | 0.01372 |
| fifo | low | 15 | 0.5905 | 0.5398 | 0.6389 | 1.341 | 1.184 | 1.484 | 0 | 0 | 0 | 2109 |  |
| spt | low | 15 | 0.6149 | 0.5529 | 0.6767 | 1.341 | 1.184 | 1.484 | 0 | 0 | 0 | 2142 |  |
| blind_ppo | low | 15 | 0.6608 | 0.6019 | 0.7154 | 1.341 | 1.183 | 1.483 | 0 | 0 | 0 | 2203 | 0.01364 |
| lpt | low | 15 | 0.775 | 0.7071 | 0.8429 | 1.339 | 1.181 | 1.481 | 0 | 0 | 0 | 2353 |  |
| threshold_spt | medium | 15 | 0.4584 | 0.4245 | 0.4908 | 0.1304 | 0.1126 | 0.1459 | 0.05136 | 0.04878 | 0.05386 | 1933 |  |
| full_ppo | medium | 15 | 0.6844 | 0.6328 | 0.7353 | 0.784 | 0.6716 | 0.8923 | 0.1713 | 0.168 | 0.1743 | 2233 | 0.03976 |
| fifo | medium | 15 | 1.041 | 0.992 | 1.086 | 4.427 | 4.225 | 4.616 | 0 | 0 | 0 | 2704 |  |
| spt | medium | 15 | 1.1 | 1.041 | 1.158 | 4.442 | 4.233 | 4.636 | 0 | 0 | 0 | 2782 |  |
| blind_ppo | medium | 15 | 1.16 | 1.103 | 1.217 | 4.434 | 4.228 | 4.628 | 0 | 0 | 0 | 2862 | 0.008868 |
| lpt | medium | 15 | 1.281 | 1.204 | 1.357 | 4.44 | 4.232 | 4.637 | 0 | 0 | 0 | 3024 |  |

## Test summary by instance size

| policy | regime | size | instances | gap_mean | gap_lo | gap_hi | breakdown_rate_mean | breakdown_rate_lo | breakdown_rate_hi | maintenance_share_mean | maintenance_share_lo | maintenance_share_hi | makespan_mean | variant_sd_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| threshold_spt | high | 15x15 | 5 | 0.8242 | 0.758 | 0.915 | 1.396 | 1.244 | 1.573 | 0.08433 | 0.08071 | 0.08716 | 2262 |  |
| full_ppo | high | 15x15 | 5 | 1.125 | 1.075 | 1.174 | 3.055 | 2.83 | 3.289 | 0.1541 | 0.1519 | 0.1563 | 2635 |  |
| fifo | high | 15x15 | 5 | 1.772 | 1.721 | 1.844 | 10.33 | 10.18 | 10.47 | 0 | 0 | 0 | 3438 |  |
| spt | high | 15x15 | 5 | 1.784 | 1.687 | 1.881 | 10.48 | 10.4 | 10.58 | 0 | 0 | 0 | 3453 |  |
| blind_ppo | high | 15x15 | 5 | 1.892 | 1.824 | 1.967 | 10.39 | 10.31 | 10.48 | 0 | 0 | 0 | 3586 |  |
| lpt | high | 15x15 | 5 | 2.14 | 2.062 | 2.197 | 10.41 | 10.36 | 10.45 | 0 | 0 | 0 | 3893 |  |
| threshold_spt | high | 20x15 | 10 | 0.9687 | 0.9234 | 1.022 | 1.363 | 1.25 | 1.47 | 0.09506 | 0.0932 | 0.09702 | 2686 |  |
| full_ppo | high | 20x15 | 10 | 1.404 | 1.35 | 1.447 | 3.713 | 3.62 | 3.799 | 0.1523 | 0.1505 | 0.1541 | 3279 |  |
| fifo | high | 20x15 | 10 | 1.98 | 1.933 | 2.022 | 11.37 | 11.27 | 11.47 | 0 | 0 | 0 | 4066 |  |
| spt | high | 20x15 | 10 | 2.039 | 1.962 | 2.114 | 11.43 | 11.3 | 11.55 | 0 | 0 | 0 | 4146 |  |
| blind_ppo | high | 20x15 | 10 | 2.113 | 2.033 | 2.182 | 11.38 | 11.26 | 11.48 | 0 | 0 | 0 | 4246 |  |
| lpt | high | 20x15 | 10 | 2.36 | 2.263 | 2.456 | 11.42 | 11.27 | 11.54 | 0 | 0 | 0 | 4583 |  |
| threshold_spt | low | 15x15 | 5 | 0.3127 | 0.2592 | 0.3661 | 0.07111 | 0.05333 | 0.08889 | 0.01201 | 0.01161 | 0.01245 | 1628 |  |
| full_ppo | low | 15x15 | 5 | 0.4152 | 0.4038 | 0.4258 | 0.04444 | 0.005926 | 0.08593 | 0.1806 | 0.1743 | 0.1866 | 1754 |  |
| fifo | low | 15x15 | 5 | 0.4795 | 0.4305 | 0.54 | 0.9511 | 0.8356 | 1.067 | 0 | 0 | 0 | 1835 |  |
| spt | low | 15x15 | 5 | 0.4913 | 0.4252 | 0.5608 | 0.9511 | 0.8356 | 1.067 | 0 | 0 | 0 | 1850 |  |
| blind_ppo | low | 15x15 | 5 | 0.5256 | 0.4696 | 0.5886 | 0.9511 | 0.8356 | 1.067 | 0 | 0 | 0 | 1892 |  |
| lpt | low | 15x15 | 5 | 0.6334 | 0.5813 | 0.6806 | 0.9511 | 0.8356 | 1.067 | 0 | 0 | 0 | 2025 |  |
| threshold_spt | low | 20x15 | 10 | 0.387 | 0.344 | 0.4273 | 0.05 | 0.04 | 0.06 | 0.01792 | 0.01717 | 0.01876 | 1893 |  |
| full_ppo | low | 20x15 | 10 | 0.5423 | 0.5195 | 0.5644 | 0.1189 | 0.09111 | 0.1467 | 0.1847 | 0.1807 | 0.188 | 2105 |  |
| fifo | low | 20x15 | 10 | 0.6461 | 0.613 | 0.6821 | 1.537 | 1.477 | 1.59 | 0 | 0 | 0 | 2246 |  |
| spt | low | 20x15 | 10 | 0.6767 | 0.625 | 0.7317 | 1.537 | 1.477 | 1.59 | 0 | 0 | 0 | 2287 |  |
| blind_ppo | low | 20x15 | 10 | 0.7284 | 0.6947 | 0.7624 | 1.536 | 1.477 | 1.59 | 0 | 0 | 0 | 2358 |  |
| lpt | low | 20x15 | 10 | 0.8458 | 0.7827 | 0.908 | 1.533 | 1.473 | 1.59 | 0 | 0 | 0 | 2517 |  |
| threshold_spt | medium | 15x15 | 5 | 0.384 | 0.3518 | 0.4156 | 0.1244 | 0.08 | 0.16 | 0.04514 | 0.04351 | 0.04684 | 1716 |  |
| full_ppo | medium | 15x15 | 5 | 0.5643 | 0.5424 | 0.5846 | 0.5185 | 0.4563 | 0.5659 | 0.1771 | 0.1749 | 0.1793 | 1939 |  |
| fifo | medium | 15x15 | 5 | 0.9344 | 0.8907 | 0.9845 | 3.902 | 3.813 | 3.991 | 0 | 0 | 0 | 2398 |  |
| spt | medium | 15x15 | 5 | 0.9806 | 0.9308 | 1.027 | 3.893 | 3.831 | 3.973 | 0 | 0 | 0 | 2455 |  |
| blind_ppo | medium | 15x15 | 5 | 1.036 | 0.9908 | 1.082 | 3.896 | 3.81 | 4 | 0 | 0 | 0 | 2524 |  |
| lpt | medium | 15x15 | 5 | 1.107 | 1.076 | 1.137 | 3.893 | 3.813 | 3.982 | 0 | 0 | 0 | 2612 |  |
| threshold_spt | medium | 20x15 | 10 | 0.4956 | 0.4708 | 0.5204 | 0.1333 | 0.1167 | 0.15 | 0.05448 | 0.05295 | 0.05614 | 2041 |  |
| full_ppo | medium | 20x15 | 10 | 0.7445 | 0.703 | 0.7815 | 0.9167 | 0.8356 | 0.9856 | 0.1683 | 0.1651 | 0.1713 | 2380 |  |
| fifo | medium | 20x15 | 10 | 1.094 | 1.058 | 1.125 | 4.69 | 4.623 | 4.75 | 0 | 0 | 0 | 2857 |  |
| spt | medium | 20x15 | 10 | 1.159 | 1.102 | 1.214 | 4.717 | 4.65 | 4.773 | 0 | 0 | 0 | 2945 |  |
| blind_ppo | medium | 20x15 | 10 | 1.223 | 1.172 | 1.271 | 4.702 | 4.634 | 4.767 | 0 | 0 | 0 | 3031 |  |
| lpt | medium | 20x15 | 10 | 1.368 | 1.302 | 1.429 | 4.713 | 4.65 | 4.777 | 0 | 0 | 0 | 3230 |  |

## Paired comparisons (a − b; negative = a lower)

| a | b | regime | metric | instances | pairs | mean_difference | lo | hi | wilcoxon_p | a_lower | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_ppo | blind_ppo | high | gap | 15 | 150 | -0.7279 | -0.765 | -0.6936 | 6.104e-05 | 1 | 0.001648 |
| full_ppo | blind_ppo | high | breakdown_rate | 15 | 150 | -7.559 | -7.682 | -7.416 | 0.0006533 | 1 | 0.005213 |
| full_ppo | blind_ppo | high | maintenance_share | 15 | 150 | 0.1529 | 0.1514 | 0.1544 | 6.104e-05 | 0 | 0.001648 |
| full_ppo | blind_ppo | low | gap | 15 | 150 | -0.1609 | -0.1925 | -0.1271 | 6.104e-05 | 0.8867 | 0.001648 |
| full_ppo | blind_ppo | low | breakdown_rate | 15 | 150 | -1.247 | -1.376 | -1.103 | 0.0006533 | 0.97 | 0.005213 |
| full_ppo | blind_ppo | low | maintenance_share | 15 | 150 | 0.1833 | 0.1798 | 0.1865 | 6.104e-05 | 0 | 0.001648 |
| full_ppo | blind_ppo | medium | gap | 15 | 150 | -0.4761 | -0.5021 | -0.4475 | 6.104e-05 | 1 | 0.001648 |
| full_ppo | blind_ppo | medium | breakdown_rate | 15 | 150 | -3.65 | -3.76 | -3.532 | 0.0006517 | 1 | 0.005213 |
| full_ppo | blind_ppo | medium | maintenance_share | 15 | 150 | 0.1713 | 0.168 | 0.1743 | 6.104e-05 | 0 | 0.001648 |
| full_ppo | threshold_spt | high | gap | 15 | 150 | 0.3909 | 0.3411 | 0.4417 | 6.104e-05 | 0.1 | 0.001648 |
| full_ppo | threshold_spt | high | breakdown_rate | 15 | 150 | 2.12 | 1.921 | 2.299 | 6.104e-05 | 0 | 0.001648 |
| full_ppo | threshold_spt | high | maintenance_share | 15 | 150 | 0.06145 | 0.05799 | 0.06501 | 6.104e-05 | 0 | 0.001648 |
| full_ppo | threshold_spt | low | gap | 15 | 150 | 0.1377 | 0.1053 | 0.1753 | 6.104e-05 | 0.08667 | 0.001648 |
| full_ppo | threshold_spt | low | breakdown_rate | 15 | 150 | 0.03704 | 0.001235 | 0.07235 | 0.07817 | 0.3733 | 0.07817 |
| full_ppo | threshold_spt | low | maintenance_share | 15 | 150 | 0.1674 | 0.1641 | 0.1704 | 6.104e-05 | 0 | 0.001648 |
| full_ppo | threshold_spt | medium | gap | 15 | 150 | 0.226 | 0.1896 | 0.261 | 6.104e-05 | 0.05333 | 0.001648 |
| full_ppo | threshold_spt | medium | breakdown_rate | 15 | 150 | 0.6536 | 0.5425 | 0.7595 | 0.0006533 | 0.04 | 0.005213 |
| full_ppo | threshold_spt | medium | maintenance_share | 15 | 150 | 0.1199 | 0.115 | 0.1248 | 6.104e-05 | 0 | 0.001648 |
| threshold_spt | spt | high | gap | 15 | 150 | -1.034 | -1.086 | -0.9834 | 6.104e-05 | 1 | 0.001648 |
| threshold_spt | spt | high | breakdown_rate | 15 | 150 | -9.737 | -9.984 | -9.479 | 0.0006533 | 1 | 0.005213 |
| threshold_spt | spt | high | maintenance_share | 15 | 150 | 0.09148 | 0.0883 | 0.09443 | 6.104e-05 | 0 | 0.001648 |
| threshold_spt | spt | low | gap | 15 | 150 | -0.2527 | -0.2878 | -0.2172 | 6.104e-05 | 0.9467 | 0.001648 |
| threshold_spt | spt | low | breakdown_rate | 15 | 150 | -1.284 | -1.431 | -1.119 | 0.0006517 | 0.9767 | 0.005213 |
| threshold_spt | spt | low | maintenance_share | 15 | 150 | 0.01595 | 0.01442 | 0.01745 | 6.104e-05 | 0 | 0.001648 |
| threshold_spt | spt | medium | gap | 15 | 150 | -0.6412 | -0.6839 | -0.5975 | 6.104e-05 | 1 | 0.001648 |
| threshold_spt | spt | medium | breakdown_rate | 15 | 150 | -4.312 | -4.507 | -4.104 | 0.0006533 | 1 | 0.005213 |
| threshold_spt | spt | medium | maintenance_share | 15 | 150 | 0.05136 | 0.04878 | 0.05386 | 6.104e-05 | 0 | 0.001648 |

## Figures

![training_reward](figures/training_reward.png)
![training_breakdowns](figures/training_breakdowns.png)
![training_maintenances](figures/training_maintenances.png)
![training_episode_length](figures/training_episode_length.png)
![diagnostics_low](figures/diagnostics_low.png)
![diagnostics_medium](figures/diagnostics_medium.png)
![diagnostics_high](figures/diagnostics_high.png)
![selection_tau](figures/selection_tau.png)
![selection_checkpoints](figures/selection_checkpoints.png)
![test_gap](figures/test_gap.png)
![test_breakdown_rate](figures/test_breakdown_rate.png)
![test_maintenance_share](figures/test_maintenance_share.png)
![test_by_size](figures/test_by_size.png)
![test_per_instance](figures/test_per_instance.png)
![paired](figures/paired.png)
