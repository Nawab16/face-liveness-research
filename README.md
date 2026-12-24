# Anti-Spoofing Face Liveness Detection

Final year project: 2D RGB face presentation-attack detection. A CLIP ViT-B/16 encoder is adapted with LoRA (rank 8), and the decision threshold is re-estimated from unlabeled target scores.

## Contents
- `train_oulu.py`, `cs_train.py` — training
- `eval_*.py`, `*_score.py`, `*_analyze.py` — evaluation and threshold calibration
- `soup.py` — averaging several seeds into one model
- `*_results.md` — recorded results
- `site/` — static demo page (stored scores only, no images of dataset subjects other than the Apache-2.0 examples in the architecture figure)

## Data
No datasets or trained weights are included. OULU-NPU, CASIA-FASD and Replay-Mobile need licence agreements from their providers; NUAA is for research use only. Get each dataset from its owner.
