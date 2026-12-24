| model | OULU P1 test | CASIA | FAS_unseen | NUAA |
|---|---|---|---|---|
| seed 3 head | 100.00 | 96.51 | 99.52 | 99.74 |
| seed 4 head | 100.00 | 98.60 | 99.58 | 99.06 |
| seed 5 head | 100.00 | 97.56 | 99.13 | 98.93 |
| ensemble of seeds 3-5 | 100.00 | 98.00 | 99.61 | 99.68 |
| **soup of seeds 3-5** | 100.00 | 98.73 | 99.52 | 99.61 |
| soup of all six seeds (no rule) | 100.00 | 99.12 | 99.25 | 99.75 |

fp32 merge check (seed 3) max |diff| = 7.06e-06 (limit 1e-3: True)
RULE 7.9 (soup 3-5): OULU>=99.0, CASIA>=94.74, unseen>=97.53, NUAA>=96.43 -> PASS=True
