"""Liste des expériences du projet. md = probabilité de « modality dropout » (S2 retiré)."""

EXPERIMENTS = {
    # --- Baselines exigées (CNN classique)
    "unet_s1":        {"arch": "unet", "modality": "s1", "md": 0.0, "label": "U-Net S1 seul"},
    "unet_s2":        {"arch": "unet", "modality": "s2", "md": 0.0, "label": "U-Net S2 seul"},
    "unet_s1s2":      {"arch": "unet", "modality": "s1s2", "md": 0.0, "label": "Fusion précoce (U-Net S1+S2 empilés)"},
    # --- Baseline Transformer (exigence commune : au moins un CNN et un Transformer)
    "segformer_s1s2": {"arch": "segformer", "modality": "s1s2", "md": 0.0, "label": "SegFormer-B1 S1+S2 empilés"},
    # --- Méthode proposée et variante forte
    "xattn_md":       {"arch": "fusion", "fusion": "xattn", "md": 0.3, "label": "Attention croisée + modality dropout (proposé)"},
    "unet_s1s2_md":   {"arch": "unet", "modality": "s1s2", "md": 0.3, "label": "Fusion précoce + modality dropout"},
    # --- Ablations
    "xattn_nomd":     {"arch": "fusion", "fusion": "xattn", "md": 0.0, "label": "Attention croisée sans modality dropout"},
    "concat_md":      {"arch": "fusion", "fusion": "concat", "md": 0.3, "label": "Double encodeur sans attention croisée"},
    "unet_vv":        {"arch": "unet", "modality": "vv", "md": 0.0, "label": "U-Net VV seul"},
    "unet_vh":        {"arch": "unet", "modality": "vh", "md": 0.0, "label": "U-Net VH seul"},
    # --- Bonus : modèle de fondation géospatial
    "prithvi":        {"arch": "prithvi", "modality": "hls", "md": 0.0, "label": "Prithvi-EO 2.0 (6 bandes HLS)"},
}

# Modèle dérivé sans entraînement : fusion tardive = moyenne des probabilités des U-Net S1 et S2
LATE_FUSION = {"late": ("unet_s1", "unet_s2", "Fusion tardive (moyenne des probabilités S1 / S2)")}

BASELINES = ["unet_s1", "unet_s2", "unet_s1s2", "segformer_s1s2"]
PROPOSED = ["xattn_md", "unet_s1s2_md"]
ABLATIONS = ["xattn_nomd", "concat_md", "unet_vv", "unet_vh"]
BONUS = ["prithvi"]
