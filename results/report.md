Curiosity feed reaches 2026-08-25 (read when this report ran).

# Storm experiments: 300 sols from one starting state

## Does dust rise into a storm? Global mean dust opacity by season (Ls)
| run | 110-130 | 130-150 | 150-170 | 170-190 | 190-210 | 210-230 | 230-250 | 250-270 |
|---|---|---|---|---|---|---|---|---|
| control | 0.21 | 0.23 | 0.29 | 0.37 | 0.42 | 0.58 | 0.72 | 0.71 |
| my34 | 0.22 | 0.25 | 0.35 | 0.51 | 2.77 | 2.67 | 1.43 | 0.96 |
| free | 0.35 | 0.34 | 0.32 | 0.33 | 0.45 | 0.55 | 0.74 | 0.85 |

## Share of the planet with opacity above 1 (percent)
| run | 110-130 | 130-150 | 150-170 | 170-190 | 190-210 | 210-230 | 230-250 | 250-270 |
|---|---|---|---|---|---|---|---|---|
| control | 0 | 0 | 0 | 0 | 0 | 4 | 19 | 16 |
| my34 | 0 | 0 | 0 | 6 | 83 | 87 | 78 | 48 |
| free | 0 | 0 | 0 | 0 | 1 | 2 | 12 | 33 |

## What the Year 34 storm changes compared with control, Ls 190-230
| latitude | daily mean ground temperature (K) | surface pressure (Pa) |
|---|---|---|
| -90 to -45 | +2.5 | +22.3 |
| -45 to -15 | +6.8 | -3.6 |
| -15 to 15 | +11.9 | -6.3 |
| 15 to 45 | +9.5 | -10.0 |
| 45 to 90 | +0.2 | -2.2 |

## Gale crater: daily ground temperature swing (max minus min, K). Model cell centre 135E -3N
| source | 110-130 | 130-150 | 150-170 | 170-190 | 190-210 | 210-230 | 230-250 | 250-270 |
|---|---|---|---|---|---|---|---|---|
| model control | 81 | 86 | 92 | 94 | 95 | 91 | 87 | 87 |
| model my34 | 81 | 87 | 91 | 93 | 42 | 56 | 78 | 85 |
| model free | 79 | 85 | 91 | 95 | 94 | 93 | 90 | 86 |
| Curiosity MY34 (storm year) | 79 | 85 | 90 | 96 | 50 | 56 | 71 | 53 |
| Curiosity other years | 80 | 81 | 85 | 89 | 87 | 88 | 82 | 87 |

# Model year 2 against Curiosity (non-storm years), by 30 degrees of Ls

| quantity | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pressure, model (Pa) | 664 | 684 | 664 | 611 | 570 | 562 | 605 | 674 | 709 | 690 | 665 | 648 |
| pressure, Curiosity (Pa) | 845 | 873 | 863 | 793 | 733 | 724 | 772 | 849 | 888 | 864 | 830 | 817 |
| pressure, model with terrain correction | 843 | 869 | 843 | 776 | 724 | 714 | 768 | 856 | 901 | 877 | 845 | 823 |
| ground temp, model (K) | 231 | 224 | 219 | 220 | 227 | 236 | 243 | 246 | 244 | 242 | 241 | 238 |
| ground temp, Curiosity (K) | 232 | 227 | 224 | 225 | 231 | 237 | 242 | 242 | 240 | 239 | 239 | 235 |

- Pressure correction factor from terrain alone: 1.270
- Pressure error: 176 Pa raw, 11.4 Pa after terrain correction (Curiosity's own seasonal range 164 Pa)
- Ground temperature error: 3.7 K raw, mean offset -0.2 K

# Score of the locked forecast (predictions/gale_outlook.csv)
No measurements yet for the forecast dates.
