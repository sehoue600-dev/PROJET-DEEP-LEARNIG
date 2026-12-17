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