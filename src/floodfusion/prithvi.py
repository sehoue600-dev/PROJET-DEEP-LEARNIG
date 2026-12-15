"""Bonus : réglage fin de Prithvi-EO 2.0 (IBM / NASA) avec TerraTorch.

Prithvi a été pré-entraîné sur 6 bandes HLS ; on lui donne les bandes Sentinel-2
équivalentes (B2, B3, B4, B8A, B11, B12). Le modèle n'utilise donc pas S1 : il sert de
référence « modèle de fondation optique ». Les poids (≈ 1,2 Go pour la version 300M) sont
téléchargés depuis Hugging Face au premier lancement.

Installation sur Colab : pip install terratorch
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .models import select_input

HLS_BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
INDICES = {"prithvi_eo_v2_300": [5, 11, 17, 23], "prithvi_eo_v2_600": [7, 15, 23, 31],
           "prithvi_eo_v2_300_tl": [5, 11, 17, 23]}


class PrithviSeg(nn.Module):
    def __init__(self, backbone: str = "prithvi_eo_v2_300", pretrained: bool = True):
        super().__init__()
        from terratorch.models import EncoderDecoderFactory
        self.net = EncoderDecoderFactory().build_model(
            task="segmentation", backbone=backbone, backbone_pretrained=pretrained,
            backbone_bands=HLS_BANDS, backbone_num_frames=1,
            necks=[{"name": "SelectIndices", "indices": INDICES[backbone]},
                   {"name": "ReshapeTokensToImage"}, {"name": "LearnedInterpolateToPyramidal"}],
            decoder="UNetDecoder", decoder_channels=[512, 256, 128, 64], num_classes=2)

    def encoder_params(self):
        return self.net.encoder.parameters()

    def forward(self, batch):
        out = self.net(select_input(batch, "hls")).output  # (B, 2, H, W)
        return (out[:, 1] - out[:, 0]).unsqueeze(1)        # logit de la classe eau
