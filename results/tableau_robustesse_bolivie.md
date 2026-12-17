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