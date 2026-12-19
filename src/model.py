"""
model.py
Builds the network in ONE place, so training, evaluation and Grad-CAM
always use exactly the same architecture.

Two ways to turn the backbone's feature map into one number:

  bands = 0 (v1-v14): GLOBAL pooling
      backbone -> feature map (512 x 16 x 12) -> average of everything -> 512 numbers -> head
      The height information (WHERE something is in the photo) is averaged away.

  bands = 8 (v15+): BAND pooling
      backbone -> feature map (512 x 16 x 12) -> average per horizontal band (8 bands from
      top to bottom) -> 512 x 8 = 4096 numbers -> head
      The head sees WHAT is in each band, so it can tell at which height the water surface is.

  head: [] -> Linear(n -> 1), or e.g. [256, 64] -> Linear-ReLU-Dropout blocks -> Linear(-> 1)

  design = "partner" (v18+, band models only): the teammate's band head
      backbone -> 1x1 conv to 128 channels (BatchNorm, ReLU) -> 8 bands (128 x 8 = 1024)
      + global average of the backbone features (512) -> 1536 numbers
      -> Dropout 0.3 -> Linear(1536 -> 256) -> ReLU -> Linear(256 -> 1) -> sigmoid (0..1 = 0..1000 g)

  classes = 4 (v17+, band models only): a SECOND output, the bottle type (A, B, C, D).
      Global average of the feature map -> Linear(512 -> 4). Used only during training as an
      extra task (multi-task learning): forward() still returns grams only, forward_both()
      returns (grams, bottle scores).

Training saves models/<run>.json with these settings; evaluation reads it.
"""
import json

import timm
import torch
from torch import nn

from config import MODELS_DIR


def make_head(n_in, head_sizes, dropout):
    """head_sizes = (256, 64) -> Linear(n_in->256) ReLU Dropout, Linear(256->64) ReLU Dropout, Linear(64->1)"""
    layers = []
    for n_out in head_sizes:
        layers += [nn.Linear(n_in, n_out), nn.ReLU(), nn.Dropout(dropout)]
        n_in = n_out
    layers.append(nn.Linear(n_in, 1))                  # the output neuron: grams / 1000
    return nn.Sequential(*layers)


class BandModel(nn.Module):
    """Backbone + band pooling + head. Works with any timm backbone (ResNet, EfficientNet, ...)."""

    def __init__(self, model_name, bands, head_sizes, dropout, pretrained, classes=0, design="ours"):
        super().__init__()
        # num_classes=0: no classification layer, we only use the feature map
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.pool = nn.AdaptiveAvgPool2d((bands, 1))   # (C, H, W) -> (C, bands, 1): one average per band
        self.design = design
        c = self.backbone.num_features                  # 512 for ResNet-18
        if design == "partner":
            self.reduce = nn.Sequential(nn.Conv2d(c, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
            self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 * bands + c, 256), nn.ReLU(),
                                    nn.Linear(256, 1))
        else:
            self.fc = make_head(c * bands, head_sizes, dropout)
        # optional bottle-type head: one score per bottle, from the average of the whole feature map
        self.classifier = nn.Linear(self.backbone.num_features, classes) if classes else None

    def forward_both(self, x):
        """Returns (grams / 1000, bottle scores or None)."""
        maps = self.backbone.forward_features(x)       # (batch, 512, 16, 12) for ResNet-18 at 512 x 384
        if self.design == "partner":
            rows = torch.flatten(self.pool(self.reduce(maps)), 1)      # (batch, 128 x 8 = 1024)
            whole = maps.mean(dim=(2, 3))                              # (batch, 512)
            grams = torch.sigmoid(self.fc(torch.cat([rows, whole], 1)))  # (batch, 1), 0..1
        else:
            bands = self.pool(maps)                     # (batch, 512, 8, 1)
            grams = self.fc(torch.flatten(bands, 1))    # (batch, 4096) -> (batch, 1)
        scores = self.classifier(maps.mean(dim=(2, 3))) if self.classifier is not None else None
        return grams, scores                            # scores: (batch, 4)

    def forward(self, x):
        return self.forward_both(x)[0]                  # evaluation, Grad-CAM: grams only


def build_model(model_name="resnet18", head_sizes=(), dropout=0.0, pretrained=True, bands=0, classes=0,
                design="ours"):
    if bands:
        return BandModel(model_name, bands, head_sizes, dropout, pretrained, classes, design)
    if classes:
        raise ValueError("The bottle-type output needs band pooling (bands > 0)")
    # global pooling (v1-v14): timm's own model, its last layer 'fc' replaced by our head
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=1)
    if head_sizes:
        model.fc = make_head(model.num_features, head_sizes, dropout)   # 512 for ResNet-18
    return model


def save_model_info(run_name, model_name, head_sizes, dropout, bands=0, classes=0, design="ours"):
    """Write models/<run>.json so the same architecture can be rebuilt later."""
    info = {"model_name": model_name, "head_sizes": list(head_sizes), "dropout": dropout,
            "bands": bands, "classes": classes, "design": design}
    (MODELS_DIR / f"{run_name}.json").write_text(json.dumps(info, indent=2))


def load_trained_model(run_name, default_model="resnet18", device="cpu"):
    """Rebuild the architecture of <run> and load its trained weights."""
    info_path = MODELS_DIR / f"{run_name}.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
    else:                                               # v1-v5: plain 512 -> 1 head
        info = {"model_name": default_model, "head_sizes": [], "dropout": 0.0}
    model = build_model(info["model_name"], info["head_sizes"], info["dropout"],
                        pretrained=False, bands=info.get("bands", 0),   # older runs: no "bands" -> 0
                        classes=info.get("classes", 0),                 # older runs: no bottle head
                        design=info.get("design", "ours"))
    model.load_state_dict(torch.load(MODELS_DIR / f"{run_name}.pt", map_location=device))
    return model.to(device).eval()
