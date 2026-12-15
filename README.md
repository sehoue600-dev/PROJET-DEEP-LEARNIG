# Cartographie des inondations par fusion radar–optique Sentinel-1 / Sentinel-2
### Attention croisée et robustesse aux nuages — Groupe 7

**IRIE Bi Sehoue / KANTE Vazoumana** — Master 2 Data Science & IA (MIAGE), Université Félix Houphouët-Boigny — Projet final de Deep Learning

Segmentation de l'eau au pixel sur **Sen1Floods11** en fusionnant Sentinel-1 (radar, VV/VH) et Sentinel-2 (optique, 13 bandes),
avec un modèle qui reste fiable quand S2 manque ou est nuageux.

> 📘 **Tout le projet est expliqué en détail dans [`docs/fiche_technique.html`](docs/fiche_technique.html)** (à ouvrir dans un navigateur) :
> physique, données, modèles, protocole, métriques, tests, état de l'art, plan de soutenance et questions probables.

---

## Méthode en bref

| | |
|---|---|
| **Baselines** | Seuillage d'Otsu sur VH · U-Net ResNet-34 sur S1, S2, S1+S2 empilés · **SegFormer-B1** (baseline Transformer) · fusion tardive |
| **Méthode proposée** | Encodeur **ResNet-34 pour S1** + encodeur **SegFormer MiT-B1 pour S2**, fusionnés **à chaque échelle** par **attention croisée bidirectionnelle** + **porte apprise** (poids S1/S2 par pixel) ; jeton appris « S2 absent » ; **modality dropout** (S2 retiré pour 30 % des exemples) |
| **Bonus** | Réglage fin de **Prithvi-EO 2.0** (TerraTorch) |
| **Protocole** | Découpage officiel 252 / 89 / 90 + **Bolivie** (crue jamais vue) · pixels « sans donnée » exclus · 5 graines · 5 scénarios : S1+S2, **S2 absent**, **nuages simulés 25 / 50 / 75 %** |
| **Évaluation** | IoU eau, F1, exactitude, précision, rappel · McNemar, Wilcoxon (tuiles), bootstrap · ablations · Grad-CAM par modalité · poids des modalités · erreurs par type de surface · paramètres, FLOPs, latence |

## Structure

```
configs/config.yaml     hyperparamètres, graines, scénarios (identiques pour tous les modèles)
data/sen1floods11/      données (S1Hand, S2Hand, LabelHand, S1OtsuLabelHand, flood_handlabeled)
data/splits/            splits.csv (identifiants des tuiles par découpage), norm_stats.json
scripts/                téléchargement des données (Python ou double-clic .bat sous Windows)
src/floodfusion/        code : data, models, train, evaluate, report, stats_tests, interpret, cost, predict, explore
notebooks/              9 notebooks Colab indépendants (00 → 08)
weights/                meilleurs modèles exportés (< 100 Mo)
results/                tableaux et figures finaux
docs/                   fiche technique
tests/                  faux jeu de données pour tester le pipeline sans GPU
```

## Données

```bash
python scripts/telecharger_sen1floods11.py            # → data/sen1floods11 (≈ 1,7 Go, 446 tuiles)
```
Sous Windows : double-cliquer `scripts/telecharger_sen1floods11.bat`. Source : bucket public Google Cloud `sen1floods11` (v1.1, partie HandLabeled),
[Bonafilia et al., CVPRW 2020](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html).
Sur Colab, les notebooks téléchargent eux-mêmes les données (2 à 4 minutes) et les mettent en cache sur le Drive.

## Exécution sur Google Colab (recommandé)

Ouvrir chaque notebook dans Colab (*Fichier > Ouvrir un notebook > GitHub*), choisir un **GPU T4**, puis *Tout exécuter*.
Chaque notebook est **indépendant** : il installe le code, récupère les données et retrouve sur le Drive (`MyDrive/projet_inondations/`)
les modèles déjà entraînés ; s'il en manque, il les entraîne. Une déconnexion ne fait rien perdre : relancer saute les runs terminés.

| Notebook | Contenu | Durée (T4) |
|---|---|---|
| `00_donnees_et_preparation` | téléchargement, découpage, normalisation, environnement | 5 min |
| `01_exploration_des_donnees` | classes, exemples, signatures radar et spectrales, contrôle qualité | 5 min |
| `02_baselines_otsu_unet_segformer` | Otsu, U-Net S1 / S2 / S1+S2, SegFormer — 5 graines | 4–5 h |
| `03_fusion_attention_croisee` | méthode proposée + fusion précoce avec modality dropout — 5 graines | 3–4 h |
| `04_ablations` | sans modality dropout, sans attention croisée, VV vs VH — 3 graines | 2–3 h |
| `05_bonus_prithvi_eo` | Prithvi-EO 2.0 (facultatif) | 1–2 h |
| `06_evaluation_robustesse_tests_statistiques` | tous scénarios, tableaux, McNemar / Wilcoxon / bootstrap | 30–45 min |
| `07_explicabilite_et_analyse_des_erreurs` | portes, Grad-CAM, gradient × entrée, erreurs par surface | 15 min |
| `08_cout_de_calcul_et_demonstration` | paramètres, FLOPs, latence, export des poids, **démo interactive Bolivie** | 10 min |

Pour partager le calcul : partager le dossier Drive `projet_inondations` entre les deux comptes et lancer les notebooks 02 à 04 avec des graines différentes (`SEEDS`).

## Reproduire chaque tableau en ligne de commande

```bash
pip install -r requirements.txt && pip install -e .
D=data/sen1floods11
python -m floodfusion.explore     --data $D --out resultats                                   # analyse exploratoire
python -m floodfusion.train       --data $D --out runs --exp unet_s1 unet_s2 unet_s1s2 segformer_s1s2 --seeds 0 1 2 3 4 --skip-existing
python -m floodfusion.train       --data $D --out runs --exp xattn_md unet_s1s2_md --seeds 0 1 2 3 4 --skip-existing
python -m floodfusion.train       --data $D --out runs --exp xattn_nomd concat_md unet_vv unet_vh --seeds 0 1 2 --skip-existing
python -m floodfusion.evaluate    --data $D --runs runs --out resultats                        # results.csv
python -m floodfusion.report      --results resultats                                          # tableaux principal / robustesse / ablations + figures
python -m floodfusion.stats_tests --data $D --runs runs --out resultats --a xattn_md --b unet_s1s2   # tests statistiques
python -m floodfusion.interpret   --data $D --runs runs --out resultats --seed 0               # explicabilité
python -m floodfusion.cost        --runs runs --out resultats                                  # coût de calcul
python -m floodfusion.predict export --runs runs --data $D --exp xattn_md --out weights        # poids < 100 Mo
python -m floodfusion.predict run --weights weights/xattn_md_best.pt --s1 X_S1Hand.tif --s2 X_S2Hand.tif --out demo --clouds 50
```

Test rapide du pipeline sans GPU ni vraies données :
```bash
python tests/make_fake_data.py /tmp/faux
python -m floodfusion.train --data /tmp/faux --exp unet_s1 xattn_md --seeds 0 --out /tmp/runs --epochs 1 --batch-size 2 --workers 0 --no-pretrained --max-steps 3
python -m floodfusion.evaluate --data /tmp/faux --runs /tmp/runs --out /tmp/res --workers 0
```

## Reproductibilité

- Toutes les valeurs dans `configs/config.yaml` ; versions des bibliothèques et GPU dans `runs/environnement.json`.
- Découpage officiel enregistré dans `data/splits/splits.csv` ; normalisation calculée sur l'entraînement seul (`norm_stats.json`).
- Nuages simulés avec une graine dérivée de l'identifiant de la tuile : mêmes nuages pour tous les modèles.
- Chaque run : `runs/<expérience>/seed<k>/{best.pt, history.csv, summary.json}`.

## Références principales

Bonafilia et al. (CVPRW 2020) · Ronneberger et al. (MICCAI 2015) · Xie et al., SegFormer (NeurIPS 2021) · Zhang et al., CMX (IEEE T-ITS 2023) ·
Neverova et al., ModDrop (TPAMI 2016) · Szwarcman et al., Prithvi-EO-2.0 (2024) · Marsocci et al., PANGAEA (2024).
Liste complète (22 références) dans la fiche technique.
