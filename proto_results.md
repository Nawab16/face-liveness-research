| score | CASIA AUC mean [seeds 0,1,2] | FAS_unseen AUC mean [seeds] |
|---|---|---|
| head (baseline) | 92.74 [99.3, 80.6, 98.3] | 97.53 [99.4, 93.6, 99.6] |
| E: 3-seed head ensemble (same value every seed) | 97.69 [97.7, 97.7, 97.7] | 98.98 [99.0, 99.0, 99.0] |
| LoRA seeds, MAX L4 | 73.85 [74.0, 73.8, 73.7] | 84.34 [84.3, 84.3, 84.4] |
| LoRA seeds, MAX L5 | 65.86 [66.2, 65.4, 66.0] | 79.23 [80.4, 78.2, 79.1] |
| LoRA seeds, MAX L6 | 61.53 [60.9, 61.6, 62.1] | 76.41 [77.2, 77.1, 75.0] |
| LoRA seeds, MAX L7 | 60.45 [61.4, 54.9, 65.1] | 76.16 [76.0, 76.7, 75.8] |
| LoRA seeds, MAX L8 (PRIMARY) | 84.32 [88.8, 77.9, 86.3] | 92.76 [91.6, 94.0, 92.7] |
| LoRA seeds, MAX L9 | 92.91 [96.9, 85.3, 96.6] | 96.48 [97.0, 95.3, 97.1] |
| LoRA seeds, MAX L10 | 95.10 [98.6, 88.0, 98.8] | 96.95 [98.2, 93.3, 99.3] |
| LoRA seeds, MAX L11 | 94.30 [99.2, 85.6, 98.1] | 96.25 [98.3, 92.0, 98.4] |
| LoRA seeds, MAX L12 | 94.35 [99.2, 85.9, 98.0] | 96.79 [98.3, 92.8, 99.2] |
| LoRA seeds, MEAN L4 | 67.22 [67.3, 66.9, 67.5] | 83.85 [84.1, 83.8, 83.7] |
| LoRA seeds, MEAN L5 | 67.50 [67.7, 66.9, 67.8] | 80.46 [80.6, 79.9, 80.8] |
| LoRA seeds, MEAN L6 | 71.97 [72.2, 70.4, 73.3] | 78.51 [78.9, 79.6, 77.0] |
| LoRA seeds, MEAN L7 | 66.36 [66.3, 64.8, 68.0] | 69.61 [68.2, 71.7, 68.9] |
| LoRA seeds, MEAN L8 | 82.76 [86.6, 76.7, 85.0] | 91.30 [89.8, 93.0, 91.0] |
| LoRA seeds, MEAN L9 | 93.14 [96.1, 87.5, 95.8] | 95.80 [96.7, 94.5, 96.3] |
| LoRA seeds, MEAN L10 | 95.65 [98.9, 89.1, 98.9] | 97.17 [98.5, 93.7, 99.3] |
| LoRA seeds, MEAN L11 | 93.86 [99.1, 84.1, 98.4] | 96.46 [97.7, 92.5, 99.2] |
| LoRA seeds, MEAN L12 | 93.50 [99.3, 83.0, 98.2] | 97.11 [98.5, 93.3, 99.5] |
| frozen CLIP (no training), MAX L6 | 57.30 [57.3, 57.3, 57.3] | 72.99 [73.0, 73.0, 73.0] |
| frozen CLIP (no training), MAX L8 | 67.81 [67.8, 67.8, 67.8] | 83.17 [83.2, 83.2, 83.2] |
| frozen CLIP (no training), MAX L10 | 86.91 [86.9, 86.9, 86.9] | 70.91 [70.9, 70.9, 70.9] |
| frozen CLIP (no training), MAX L12 | 84.81 [84.8, 84.8, 84.8] | 52.85 [52.8, 52.8, 52.8] |
| frozen CLIP (no training), MEAN L6 | 69.49 [69.5, 69.5, 69.5] | 76.33 [76.3, 76.3, 76.3] |
| frozen CLIP (no training), MEAN L8 | 62.99 [63.0, 63.0, 63.0] | 78.20 [78.2, 78.2, 78.2] |
| frozen CLIP (no training), MEAN L10 | 81.44 [81.4, 81.4, 81.4] | 66.00 [66.0, 66.0, 66.0] |
| frozen CLIP (no training), MEAN L12 | 77.70 [77.7, 77.7, 77.7] | 44.63 [44.6, 44.6, 44.6] |
| F: rank-mean(head, MAX L8) | 91.92 [97.5, 82.3, 95.9] | 97.15 [97.5, 95.7, 98.2] |

RULE 7.3 primary (MAX L8): mean>=94.74: False (84.32); beats head on seed 1 (80.59): False (77.93); unseen not lower by >1: False (92.76) -> PASS=False
RULE 7.3 fusion F: mean: False (91.92); seed1: True (82.33); unseen: True (97.15) -> PASS=False
