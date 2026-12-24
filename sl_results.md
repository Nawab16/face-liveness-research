secondlife target: 1119 images (live 395), 15 models

| model | AUC | U0 | U1 | U2 | U3 | U4 | oracle |
|---|---|---|---|---|---|---|---|
| cs_seed0 | 59.1 | 47.3 | 35.8 | 35.8 | 36.8 | 41.2 | 41.5 |
| cs_seed1 | 62.6 | 36.3 | 35.8 | 35.8 | 35.7 | 36.1 | 38.0 |
| cs_seed2 | 55.4 | 53.2 | 50.1 | 48.9 | 50.4 | 50.7 | 44.3 |
| cs_soup | 63.2 | 51.1 | 35.1 | 36.3 | 38.8 | 33.3 | 37.9 |
| ms_seed0 | 70.8 | 35.8 | 37.1 | 39.4 | 39.6 | 36.3 | 33.3 |
| ms_seed1 | 71.0 | 34.5 | 33.5 | 33.5 | 33.2 | 34.8 | 34.5 |
| ms_seed2 | 65.9 | 37.5 | 39.9 | 42.1 | 42.0 | 38.4 | 38.7 |
| ms_soup | 74.0 | 30.9 | 36.9 | 37.0 | 37.4 | 35.2 | 30.6 |
| oulu_seed0 | 82.9 | 37.5 | 40.5 | 42.9 | 43.7 | 20.3 | 19.0 |
| oulu_seed1 | 79.5 | 27.0 | 26.2 | 23.7 | 23.8 | 28.7 | 24.2 |
| oulu_seed2 | 84.5 | 39.5 | 39.9 | 19.5 | 17.5 | 29.2 | 17.2 |
| oulu_seed3 | 79.0 | 34.2 | 25.9 | 25.5 | 25.5 | 30.1 | 24.0 |
| oulu_seed4 | 83.2 | 29.3 | 40.7 | 43.0 | 43.6 | 31.7 | 19.2 |
| oulu_seed5 | 83.3 | 42.7 | 19.2 | 19.1 | 19.0 | 27.3 | 19.2 |
| oulu_soup | 81.6 | 19.2 | 24.2 | 19.6 | 20.5 | 26.6 | 19.7 |
| **mean** | 73.1 | 37.1 | 34.7 | 33.5 | 33.8 | 33.3 | 29.4 |

R13.1: mean ACER U0 37.1 vs oracle 29.4 (gap 7.7 pp)
  U1: mean 34.7, beats U0 in 53% of cells -> does NOT replicate
  U2: mean 33.5, beats U0 in 60% of cells -> does NOT replicate
  U3: mean 33.8, beats U0 in 60% of cells -> does NOT replicate
  U4: mean 33.3, beats U0 in 53% of cells -> does NOT replicate

R13.2 paired bootstrap over 71 cells (2000 resamples), mean ACER difference [95% CI]:
  U0 - U2: 12.63 [9.34, 16.30] -> excludes 0
  U1 - U2: 0.92 [-0.31, 2.36] -> indistinguishable
  U3 - U2: -0.31 [-0.69, 0.09] -> indistinguishable
  U4 - U2: 2.26 [0.66, 3.79] -> excludes 0
  U2 - oracle: 1.82 [0.78, 3.07] -> excludes 0
  overall mean ACER on 71 cells: U0 28.3, U1 16.6, U2 15.7, U3 15.4, U4 17.9, oracle 13.9

R13.3 per-attack (ISO) at U0 / U1 / U2, model = pooled soup (ms_soup); CASIA and secondlife also for the OULU soup:
- ms_soup [casia]: U0: print 0.0, replay 0.0 | APCERmax 0.0 BPCER 62.2 ACER_iso 31.1 || U1: print 0.6, replay 0.0 | APCERmax 0.6 BPCER 12.2 ACER_iso 6.4 || U2: print 10.6, replay 0.0 | APCERmax 10.6 BPCER 1.1 ACER_iso 5.8
- ms_soup [sl]: U0: fake_mannequin 66.5, fake_mask 21.1, fake_printed 0.0, fake_screen 18.2, fake_unknown 32.4 | APCERmax 66.5 BPCER 30.4 ACER_iso 48.4 || U1: fake_mannequin 94.8, fake_mask 44.1, fake_printed 12.3, fake_screen 22.6, fake_unknown 84.1 | APCERmax 94.8 BPCER 14.7 ACER_iso 54.8 || U2: fake_mannequin 94.8, fake_mask 45.4, fake_printed 12.3, fake_screen 22.6, fake_unknown 85.0 | APCERmax 94.8 BPCER 14.4 ACER_iso 54.6
- oulu_soup [casia]: U0: print 0.0, replay 0.0 | APCERmax 0.0 BPCER 78.9 ACER_iso 39.4 || U1: print 11.1, replay 1.1 | APCERmax 11.1 BPCER 2.2 ACER_iso 6.7 || U2: print 18.3, replay 1.1 | APCERmax 18.3 BPCER 0.0 ACER_iso 9.2
- oulu_soup [sl]: U0: fake_mannequin 0.0, fake_mask 45.4, fake_printed 0.0, fake_screen 10.2, fake_unknown 7.2 | APCERmax 45.4 BPCER 24.8 ACER_iso 35.1 || U1: fake_mannequin 26.5, fake_mask 71.7, fake_printed 4.1, fake_screen 18.2, fake_unknown 26.6 | APCERmax 71.7 BPCER 16.2 ACER_iso 44.0 || U2: fake_mannequin 7.7, fake_mask 60.5, fake_printed 0.0, fake_screen 13.1, fake_unknown 11.1 | APCERmax 60.5 BPCER 19.2 ACER_iso 39.9
- cs_soup [oulu]: U0: print 45.8, replay 34.6 | APCERmax 45.8 BPCER 17.5 ACER_iso 31.7 || U1: print 49.2, replay 43.3 | APCERmax 49.2 BPCER 3.3 ACER_iso 26.2 || U2: print 52.5, replay 46.2 | APCERmax 52.5 BPCER 1.7 ACER_iso 27.1

R13.4 bootstrap 95% CIs (500 resamples) for ms_soup: AUC and ACER at U0 / U1 / U2 (CASIA = video-level; the others image/item-level, optimistic):

| target | n | AUC | ACER U0 | ACER U1 | ACER U2 | ACER oracle |
|---|---|---|---|---|---|---|
| casia | 360 | 99.6 [99.0, 100.0] | 31.1 [26.8, 35.8] | 6.3 [1.2, 10.4] | 4.1 [2.0, 6.6] | 2.2 [0.4, 6.0] |
| unseen | 122 | 98.6 [97.1, 99.8] | 16.7 [11.3, 22.0] | 4.9 [1.8, 8.8] | 4.9 [1.8, 11.3] | 4.9 [1.2, 10.5] |
| nuaa | 9123 | 99.9 [99.9, 100.0] | 0.7 [0.6, 0.9] | 0.8 [0.6, 0.9] | 1.1 [0.9, 1.4] | 0.7 [0.6, 0.9] |
| sl | 1119 | 74.0 [71.0, 77.0] | 30.9 [28.3, 33.7] | 36.9 [34.4, 39.3] | 37.0 [34.5, 39.5] | 30.6 [27.8, 33.7] |
