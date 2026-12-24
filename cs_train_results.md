| model | CelebA-Spoof test | OULU P1 test | CASIA | FAS_unseen | NUAA |
|---|---|---|---|---|---|
| CS-trained seed 0 head | 99.79 | 79.60 | 99.58 | 94.58 | 97.54 |
| CS-trained seed 1 head | 99.88 | 74.55 | 98.88 | 89.76 | 96.33 |
| CS-trained seed 2 head | 99.94 | 85.22 | 99.41 | 95.75 | 98.82 |
| **CS-trained mean** | 99.87 | 79.79 | 99.29 | 93.37 | 97.56 |
| CS ensemble 0-2 | 99.91 | 81.37 | 99.51 | 92.32 | 98.66 |
| CS soup 0-2 | 99.87 | 74.64 | 99.80 | 96.48 | 97.79 |

OULU-trained B/16 reference means (CASIA, FAS_unseen, NUAA): {'casia': 95.15, 'unseen': 98.47, 'nuaa': 97.84}
R10.1 intra sanity (every seed CS test AUC >= 95): True
R10.2 targets >= OULU-trained: 1/3; any lower by >3 pp: True -> verdict: OULU source better
R10.3 soup >= median seed on all 5 columns (CS test incl.): False
