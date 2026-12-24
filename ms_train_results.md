| model | CelebA-Spoof test | OULU P1 test | CASIA | FAS_unseen | NUAA |
|---|---|---|---|---|---|
| CS-trained seed 0 head | 99.91 | 100.00 | 99.80 | 98.19 | 99.95 |
| CS-trained seed 1 head | 99.88 | 100.00 | 98.15 | 98.95 | 99.56 |
| CS-trained seed 2 head | 99.93 | 100.00 | 96.67 | 95.97 | 99.86 |
| **CS-trained mean** | 99.91 | 100.00 | 98.21 | 97.70 | 99.79 |
| CS ensemble 0-2 | 99.94 | 100.00 | 99.48 | 99.13 | 99.94 |
| CS soup 0-2 | 99.91 | 100.00 | 99.58 | 98.64 | 99.95 |

OULU-trained B/16 reference means (CASIA, FAS_unseen, NUAA): {'casia': 95.15, 'unseen': 98.47, 'nuaa': 97.84}
R10.1 intra sanity (every seed CS test AUC >= 95): True
R10.2 targets >= OULU-trained: 2/3; any lower by >3 pp: False -> verdict: CS source better
R10.3 soup >= median seed on all 5 columns (CS test incl.): True
