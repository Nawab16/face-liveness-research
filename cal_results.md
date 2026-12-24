cells (model x target) at native prior: 56

| prior | U0 | U1 | U2 | U3 | U4 | oracle | U2<U0 (cells) |
|---|---|---|---|---|---|---|---|
| native | 26.0 | 11.7 | 10.9 | 10.4 | 13.8 | 9.7 | 84% |
| 0.1 | 26.1 | 12.5 | 14.5 | 12.3 | 25.0 | 8.9 | 71% |
| 0.5 | 26.0 | 12.0 | 10.8 | 10.8 | 12.8 | 9.5 | 84% |
| 0.9 | 25.9 | 15.3 | 16.8 | 15.3 | 22.5 | 9.2 | 64% |

By source regime and target (native prior, mean ACER %):

| regime | target | U0 | U1 | U2 | U3 | U4 | oracle |
|---|---|---|---|---|---|---|---|
| oulu | casia | 25.7 | 9.5 | 14.2 | 11.9 | 9.4 | 8.8 |
| oulu | unseen | 12.8 | 5.8 | 6.5 | 6.0 | 6.0 | 6.5 |
| oulu | nuaa | 21.9 | 7.4 | 6.9 | 6.5 | 9.2 | 4.9 |
| oulu | celeba | 38.7 | 19.4 | 19.3 | 19.5 | 24.8 | 19.5 |
| cs | casia | 47.4 | 5.5 | 5.7 | 3.3 | 8.8 | 2.9 |
| cs | unseen | 35.2 | 16.2 | 18.9 | 19.2 | 16.6 | 14.1 |
| cs | nuaa | 27.3 | 21.0 | 6.1 | 7.0 | 23.4 | 5.9 |
| cs | oulu | 29.2 | 25.0 | 24.0 | 25.5 | 28.4 | 29.1 |
| ms | casia | 33.6 | 14.5 | 6.8 | 5.4 | 15.7 | 5.3 |
| ms | unseen | 15.7 | 7.2 | 7.5 | 7.0 | 11.4 | 7.7 |
| ms | nuaa | 1.8 | 1.3 | 1.6 | 1.6 | 2.5 | 1.1 |

R12.1 repair: mean ACER U2 10.9 vs U0 26.0 (needs <= 16.0); win-rate 84% (needs >= 70%) -> True
R12.2 prior robustness (pi 0.1, 0.9): U2 <= U0 on average -> True
R12.3 gap to oracle: 1.2 pp (needs <= 10) -> True
ALL RULES: True
