"""Modèles : U-Net ResNet-34 (S1, S2, S1+S2, VV, VH), SegFormer-B1 (baseline Transformer)
et réseau de fusion à double encodeur avec attention croisée (méthode proposée).

Tous les modèles prennent le dict du Dataset (s1, s2, s2_avail) et renvoient des logits (B, 1, H, W).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from .data import HLS_IDX

IN_CHANNELS = {"s1": 2, "vv": 1, "vh": 1, "s2": 13, "s1s2": 15, "hls": 6}


def select_input(batch: dict, modality: str) -> torch.Tensor:
    s1, s2 = batch["s1"], batch["s2"]
    if modality == "s1":
        return s1
    if modality == "vv":
        return s1[:, 0:1]
    if modality == "vh":
        return s1[:, 1:2]
    if modality == "s2":
        return s2
    if modality == "s1s2":
        return torch.cat([s1, s2], 1)
    if modality == "hls":
        return s2[:, HLS_IDX]
    raise ValueError(modality)


def uses_s2(modality_or_arch: str) -> bool:
    return modality_or_arch in {"s2", "s1s2", "hls", "fusion"}


# ----------------------------------------------------------------------------- U-Net
class UNet(nn.Module):
    """U-Net ResNet-34 (segmentation_models_pytorch). Fusion précoce si modality='s1s2'."""

    def __init__(self, modality: str, pretrained: bool = True):
        super().__init__()
        self.modality = modality
        self.net = smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None,
                            in_channels=IN_CHANNELS[modality], classes=1)

    def encoder_params(self):
        return self.net.encoder.parameters()

    def forward(self, batch):
        return self.net(select_input(batch, self.modality))


# ------------------------------------------------------------------ encodeur SegFormer
def _replace_first_conv(model: nn.Module, in_ch: int):
    """Remplace la 1re convolution à 3 canaux par une convolution à `in_ch` canaux,
    initialisée avec la moyenne des poids RGB pré-entraînés (x 3 / in_ch)."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            new = nn.Conv2d(in_ch, mod.out_channels, mod.kernel_size, mod.stride, mod.padding,
                            bias=mod.bias is not None)
            with torch.no_grad():
                new.weight.copy_(mod.weight.mean(1, keepdim=True).repeat(1, in_ch, 1, 1) * 3.0 / in_ch)
                if mod.bias is not None:
                    new.bias.copy_(mod.bias)
            parent = model
            *path, last = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, new)
            return
    raise RuntimeError("Aucune convolution à 3 canaux trouvée")


class SegformerEncoder(nn.Module):
    """Encodeur MiT (SegFormer) à 13 canaux ; sorties aux pas 4, 8, 16, 32."""

    def __init__(self, in_ch: int = 13, variant: str = "nvidia/mit-b1", pretrained: bool = True):
        super().__init__()
        from transformers import SegformerConfig, SegformerModel
        if pretrained:
            m = SegformerModel.from_pretrained(variant)
            _replace_first_conv(m, in_ch)
            m.config.num_channels = in_ch
        else:  # configuration MiT-b1, poids aléatoires (tests hors ligne)
            m = SegformerModel(SegformerConfig(num_channels=in_ch, hidden_sizes=[64, 128, 320, 512],
                                               depths=[2, 2, 2, 2], num_attention_heads=[1, 2, 5, 8]))
        self.m = m
        self.channels = list(m.config.hidden_sizes)

    def forward(self, x):
        out = self.m(pixel_values=x, output_hidden_states=True)
        return list(out.hidden_states)[-4:]


class SegFormerSeg(nn.Module):
    """Baseline Transformer : SegFormer-B1 complet (encodeur MiT + décodeur All-MLP) sur les
    bandes empilées (fusion précoce). Les logits sortent au pas 4 et sont ré-échantillonnés."""

    def __init__(self, modality: str = "s1s2", variant: str = "nvidia/mit-b1", pretrained: bool = True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        self.modality = modality
        in_ch = IN_CHANNELS[modality]
        if pretrained:
            m = SegformerForSemanticSegmentation.from_pretrained(variant, num_labels=1)
            _replace_first_conv(m, in_ch)
            m.config.num_channels = in_ch
        else:
            m = SegformerForSemanticSegmentation(SegformerConfig(
                num_channels=in_ch, hidden_sizes=[64, 128, 320, 512], depths=[2, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8], decoder_hidden_size=256, num_labels=1))
        self.m = m

    def encoder_params(self):
        return self.m.segformer.parameters()

    def forward(self, batch):
        x = select_input(batch, self.modality)
        logits = self.m(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


# ---------------------------------------------------------------- attention croisée
class EfficientCrossAttention(nn.Module):
    """Attention croisée : requêtes = modalité A (pleine résolution du niveau),
    clés/valeurs = modalité B, sous-échantillonnée d'un facteur `sr` (comme SegFormer)."""

    def __init__(self, dim: int, heads: int, sr: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.reduce = nn.Conv2d(dim, dim, sr, sr) if sr > 1 else nn.Identity()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.last_weights = None

    def forward(self, a, b, keep_weights: bool = False):
        bsz, c, h, w = a.shape
        q = self.norm_q(a.flatten(2).transpose(1, 2))
        kv = self.norm_kv(self.reduce(b).flatten(2).transpose(1, 2))
        out, wts = self.attn(q, kv, kv, need_weights=keep_weights)
        if keep_weights:
            self.last_weights = wts.detach()
        return out.transpose(1, 2).reshape(bsz, c, h, w)


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class FusionBlock(nn.Module):
    """Fusion d'un niveau : projection, (attention croisée dans les deux sens), porte
    apprise g = poids accordé à S1 (1 - g = poids accordé à S2), pixel par pixel.

    Quand S2 manque (s2_avail = False), ses caractéristiques sont remplacées par un
    jeton appris « S2 absent ».
    """

    def __init__(self, c1, c2, dim, heads, sr, mode="xattn"):
        super().__init__()
        self.mode = mode
        self.p1 = conv_bn_relu(c1, dim, 1)
        self.p2 = conv_bn_relu(c2, dim, 1)
        self.missing = nn.Parameter(torch.zeros(1, dim, 1, 1))
        if mode == "xattn":
            self.att_12 = EfficientCrossAttention(dim, heads, sr)  # S1 interroge S2
            self.att_21 = EfficientCrossAttention(dim, heads, sr)  # S2 interroge S1
        self.gate = nn.Sequential(conv_bn_relu(2 * dim, dim // 2), nn.Conv2d(dim // 2, 1, 1))
        self.out = conv_bn_relu(dim, dim)

    def forward(self, f1, f2, s2_avail):
        a = self.p1(f1)
        b = self.p2(f2)
        if b.shape[-2:] != a.shape[-2:]:
            b = F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)
        m = s2_avail.view(-1, 1, 1, 1).to(b.dtype)
        b = m * b + (1 - m) * self.missing.to(b.dtype).expand_as(b)
        if self.mode == "xattn":
            a, b = a + self.att_12(a, b), b + self.att_21(b, a)
        g = torch.sigmoid(self.gate(torch.cat([a, b], 1)))
        return self.out(g * a + (1 - g) * b), g


class FusionNet(nn.Module):
    """Deux encodeurs (ResNet-34 pour S1, SegFormer MiT-b1 pour S2), fusion à chaque
    échelle (pas 4, 8, 16, 32), décodeur de type U-Net avec un étage de raffinement
    au pas 2 à partir de S1.

    fusion = 'xattn' (attention croisée + porte) ou 'concat' (ablation : porte seule,
    sans attention croisée).
    """

    def __init__(self, fusion="xattn", pretrained=True, segformer="nvidia/mit-b1",
                 dims=(64, 128, 256, 256), heads=(1, 2, 4, 8), sr=(8, 4, 2, 1)):
        super().__init__()
        self.s1_enc = smp.encoders.get_encoder("resnet34", in_channels=2, depth=5,
                                               weights="imagenet" if pretrained else None)
        self.s2_enc = SegformerEncoder(13, segformer, pretrained)
        c1 = self.s1_enc.out_channels[2:]  # pas 4, 8, 16, 32 : 64, 128, 256, 512
        c2 = self.s2_enc.channels
        self.fuse = nn.ModuleList(FusionBlock(c1[i], c2[i], dims[i], heads[i], sr[i], fusion)
                                  for i in range(4))
        self.up = nn.ModuleList(conv_bn_relu(dims[i + 1] + dims[i], dims[i]) for i in range(3))
        self.refine = conv_bn_relu(dims[0] + self.s1_enc.out_channels[1], 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.last_gates = None

    def encoder_params(self):
        return list(self.s1_enc.parameters()) + list(self.s2_enc.parameters())

    def forward(self, batch):
        s1, s2 = batch["s1"], batch["s2"]
        avail = batch["s2_avail"].to(s1.device)
        h, w = s1.shape[-2:]
        f1 = self.s1_enc(s1)
        # L'encodeur S2 ne voit que les exemples où S2 est disponible (une entrée nulle
        # rend la LayerNorm de SegFormer instable) ; les autres reçoivent le jeton « S2 absent ».
        idx = avail.nonzero().flatten()
        if len(idx) == len(avail):
            f2 = self.s2_enc(s2)
        else:
            sub = self.s2_enc(s2[idx]) if len(idx) else None
            f2 = []
            for i, c in enumerate(self.s2_enc.channels):
                shape = sub[i].shape[-2:] if sub is not None else f1[i + 2].shape[-2:]
                z = s1.new_zeros((len(avail), c) + tuple(shape))
                f2.append(z.index_copy(0, idx, sub[i].to(z.dtype)) if sub is not None else z)
        fused, gates = [], []
        for i in range(4):
            f, g = self.fuse[i](f1[i + 2], f2[i], avail)
            fused.append(f)
            gates.append(g)
        self.last_gates = gates
        x = fused[3]
        for i in (2, 1, 0):
            x = F.interpolate(x, size=fused[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.up[i](torch.cat([x, fused[i]], 1))
        x = F.interpolate(x, size=f1[1].shape[-2:], mode="bilinear", align_corners=False)
        x = self.refine(torch.cat([x, f1[1]], 1))
        x = self.head(x)
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)


# --------------------------------------------------------------------------- fabrique
def build_model(cfg: dict, pretrained: bool = True) -> nn.Module:
    arch = cfg["arch"]
    if arch == "unet":
        return UNet(cfg["modality"], pretrained)
    if arch == "segformer":
        return SegFormerSeg(cfg["modality"], cfg.get("segformer", "nvidia/mit-b1"), pretrained)
    if arch == "fusion":
        return FusionNet(cfg.get("fusion", "xattn"), pretrained, cfg.get("segformer", "nvidia/mit-b1"))
    if arch == "prithvi":
        from .prithvi import PrithviSeg
        return PrithviSeg(cfg.get("backbone", "prithvi_eo_v2_300"), pretrained)
    raise ValueError(arch)
