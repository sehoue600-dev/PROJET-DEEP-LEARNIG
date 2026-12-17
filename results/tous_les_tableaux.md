## tableau_principal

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

## tableau_robustesse

| Méthode | S1+S2 | S2 absent | Nuages 25 % | Nuages 50 % | Nuages 75 % | Perte si S2 absent (points) | Perte à 50 % de nuages (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seuillage d'Otsu sur VH | 54.6 | 54.6 | 54.6 | 54.6 | 54.6 | 0.0 | 0.0 |
| U-Net S1 seul | 68.2 ± 1.7 | 68.2 ± 1.7 | 68.2 ± 1.7 | 68.2 ± 1.7 | 68.2 ± 1.7 | 0.0 | 0.0 |
| U-Net S2 seul | 82.4 ± 1.5 | 0.0 ± 0.0 | 61.7 ± 13.8 | 39.5 ± 9.4 | 22.9 ± 3.8 | 82.4 | 42.8 |
| Fusion précoce (U-Net S1+S2 empilés) | 83.8 ± 1.0 | 3.8 ± 8.1 | 64.5 ± 12.5 | 44.8 ± 12.2 | 30.3 ± 11.2 | 80.0 | 39.0 |
| SegFormer-B1 S1+S2 empilés | 82.2 ± 0.4 | 0.4 ± 0.7 | 68.5 ± 0.6 | 44.2 ± 2.3 | 26.2 ± 5.3 | 81.8 | 37.9 |
| Fusion tardive (moyenne des probabilités S1 / S2) | 79.7 ± 1.8 | 68.2 ± 1.7 | 67.7 ± 16.1 | 57.7 ± 19.7 | 51.3 ± 21.5 | 11.6 | 22.1 |
| Fusion précoce + modality dropout | 82.8 ± 1.7 | 60.1 ± 8.8 | 57.5 ± 16.0 | 38.0 ± 13.9 | 25.2 ± 12.5 | 22.7 | 44.8 |
| Attention croisée + modality dropout (proposé) | 83.5 ± 0.6 | 65.7 ± 2.1 | 68.2 ± 1.4 | 43.7 ± 3.0 | 27.1 ± 6.8 | 17.8 | 39.8 |
| Prithvi-EO 2.0 (6 bandes HLS) | 83.1 ± 0.8 | 0.0 ± 0.0 | 43.9 ± 4.4 | 31.7 ± 10.2 | 19.8 ± 5.0 | 83.1 | 51.4 |
| Double encodeur sans attention croisée | 82.8 ± 1.2 | 64.7 ± 1.7 | 74.0 ± 4.5 | 66.3 ± 2.8 | 59.7 ± 3.5 | 18.1 | 16.5 |
| Attention croisée sans modality dropout | 84.3 ± 1.1 | 0.0 ± 0.0 | 70.0 ± 2.1 | 48.6 ± 5.9 | 30.1 ± 12.6 | 84.3 | 35.8 |

## tableau_robustesse_bolivie

| Méthode | S1+S2 | S2 absent | Nuages 25 % | Nuages 50 % | Nuages 75 % | Perte si S2 absent (points) | Perte à 50 % de nuages (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seuillage d'Otsu sur VH | 69.7 | 69.7 | 69.7 | 69.7 | 69.7 | 0.0 | 0.0 |
| U-Net S1 seul | 66.1 ± 4.4 | 66.1 ± 4.4 | 66.1 ± 4.4 | 66.1 ± 4.4 | 66.1 ± 4.4 | 0.0 | 0.0 |
| U-Net S2 seul | 77.6 ± 4.4 | 0.0 ± 0.0 | 55.4 ± 10.9 | 38.9 ± 8.3 | 21.1 ± 1.8 | 77.6 | 38.7 |
| Fusion précoce (U-Net S1+S2 empilés) | 79.1 ± 1.0 | 1.8 ± 4.0 | 59.2 ± 8.8 | 43.3 ± 9.9 | 25.6 ± 6.1 | 77.3 | 35.8 |
| SegFormer-B1 S1+S2 empilés | 80.2 ± 1.6 | 0.0 ± 0.0 | 60.2 ± 2.6 | 42.4 ± 2.0 | 23.2 ± 11.8 | 80.2 | 37.8 |
| Fusion tardive (moyenne des probabilités S1 / S2) | 79.4 ± 1.4 | 66.1 ± 4.4 | 65.4 ± 12.8 | 54.9 ± 17.2 | 45.4 ± 20.2 | 13.2 | 24.4 |
| Fusion précoce + modality dropout | 69.4 ± 11.3 | 44.8 ± 21.9 | 46.2 ± 15.2 | 32.3 ± 11.3 | 19.6 ± 4.9 | 24.5 | 37.1 |
| Attention croisée + modality dropout (proposé) | 79.5 ± 2.1 | 40.3 ± 13.0 | 55.4 ± 5.0 | 35.5 ± 6.0 | 14.8 ± 3.6 | 39.2 | 44.0 |
| Prithvi-EO 2.0 (6 bandes HLS) | 76.1 ± 3.1 | 0.0 ± 0.0 | 45.9 ± 6.9 | 31.0 ± 9.1 | 20.0 ± 1.6 | 76.1 | 45.1 |
| Double encodeur sans attention croisée | 79.0 ± 2.0 | 55.0 ± 10.2 | 63.8 ± 5.0 | 53.9 ± 9.2 | 44.1 ± 12.0 | 24.0 | 25.1 |
| Attention croisée sans modality dropout | 78.4 ± 1.4 | 0.0 ± 0.0 | 59.2 ± 6.2 | 39.5 ± 7.9 | 21.4 ± 13.0 | 78.4 | 38.9 |

## tableau_ablations

| Variante | IoU eau — S1+S2 | IoU eau — S2 absent | IoU eau — Nuages 50 % |
| --- | --- | --- | --- |
| Attention croisée + modality dropout (proposé) | 83.5 ± 0.6 | 65.7 ± 2.1 | 43.7 ± 3.0 |
| Attention croisée sans modality dropout | 84.3 ± 1.1 | 0.0 ± 0.0 | 48.6 ± 5.9 |
| Double encodeur sans attention croisée | 82.8 ± 1.2 | 64.7 ± 1.7 | 66.3 ± 2.8 |
| U-Net S1 seul | 68.2 ± 1.7 | 68.2 ± 1.7 | 68.2 ± 1.7 |
| U-Net VV seul | 57.9 ± 0.7 | 57.9 ± 0.7 | 57.9 ± 0.7 |
| U-Net VH seul | 64.3 ± 1.2 | 64.3 ± 1.2 | 64.3 ± 1.2 |
