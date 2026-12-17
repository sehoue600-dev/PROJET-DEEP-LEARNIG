| Méthode | IoU eau — Test officiel | F1 — Test officiel | Exactitude — Test officiel | IoU eau — Bolivie | F1 — Bolivie | Exactitude — Bolivie | Graines |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seuillage d'Otsu sur VH | 54.6 | 70.6 | 92.4 | 69.7 | 82.2 | 94.0 | 1 |
| U-Net S1 seul | 68.2 ± 1.7 | 81.1 ± 1.2 | 95.3 ± 0.3 | 66.1 ± 4.4 | 79.6 ± 3.2 | 93.2 ± 0.9 | 5 |
| U-Net S2 seul | 82.4 ± 1.5 | 90.3 ± 0.9 | 97.7 ± 0.2 | 77.6 ± 4.4 | 87.4 ± 2.9 | 96.3 ± 0.7 | 5 |
| Fusion précoce (U-Net S1+S2 empilés) | 83.8 ± 1.0 | 91.2 ± 0.6 | 97.8 ± 0.1 | 79.1 ± 1.0 | 88.3 ± 0.6 | 96.5 ± 0.1 | 5 |
| SegFormer-B1 S1+S2 empilés | 82.2 ± 0.4 | 90.2 ± 0.2 | 97.6 ± 0.0 | 80.2 ± 1.6 | 89.0 ± 1.0 | 96.7 ± 0.2 | 5 |
| Fusion tardive (moyenne des probabilités S1 / S2) | 79.7 ± 1.8 | 88.7 ± 1.1 | 97.3 ± 0.2 | 79.4 ± 1.4 | 88.5 ± 0.9 | 96.5 ± 0.2 | 5 |
| Fusion précoce + modality dropout | 82.8 ± 1.7 | 90.6 ± 1.0 | 97.7 ± 0.2 | 69.4 ± 11.3 | 81.5 ± 8.3 | 94.9 ± 1.8 | 5 |
| Attention croisée + modality dropout (proposé) | 83.5 ± 0.6 | 91.0 ± 0.3 | 97.8 ± 0.1 | 79.5 ± 2.1 | 88.6 ± 1.3 | 96.6 ± 0.3 | 5 |
| Prithvi-EO 2.0 (6 bandes HLS) | 83.1 ± 0.8 | 90.8 ± 0.5 | 97.7 ± 0.1 | 76.1 ± 3.1 | 86.4 ± 2.0 | 96.0 ± 0.5 | 3 |