"""
model.py
Builds the network in ONE place, so training, evaluation and Grad-CAM
always use exactly the same architecture.

  backbone : pretrained ResNet (timm) -> global pooling -> 512 numbers per photo
  head     : either one layer  Linear(512 -> 1)                      (v1-v5)
             or a small MLP     512 -> 256 -> 64 -> 1 with ReLU and Dropout

Training saves models/<run>.json with the head settings; evaluation reads it.
"""
import json

import timm
import torch
from torch import nn

from config import MODELS_DIR


def build_model(model_name="resnet18", head_sizes=(), dropout=0.0, pretrained=True):
    """
    head_sizes = ()        -> Linear(512 -> 1)
    head_sizes = (256, 64) -> Linear(512->256) ReLU Dropout, Linear(256->64) ReLU Dropout, Linear(64->1)
    """
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=1)
    if head_sizes:
        layers, n_in = [], model.num_features          # 512 for ResNet-18
        for n_out in head_sizes:
            layers += [nn.Linear(n_in, n_out), nn.ReLU(), nn.Dropout(dropout)]
            n_in = n_out
        layers.append(nn.Linear(n_in, 1))               # the output neuron
        model.fc = nn.Sequential(*layers)               # replaces the single 512 -> 1 layer
    return model


def save_model_info(run_name, model_name, head_sizes, dropout):
    """Write models/<run>.json so the same architecture can be rebuilt later."""
    info = {"model_name": model_name, "head_sizes": list(head_sizes), "dropout": dropout}
    (MODELS_DIR / f"{run_name}.json").write_text(json.dumps(info, indent=2))


def load_trained_model(run_name, default_model="resnet18", device="cpu"):
    """Rebuild the architecture of <run> and load its trained weights."""
    info_path = MODELS_DIR / f"{run_name}.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
    else:                                               # v1-v5: plain 512 -> 1 head
        info = {"model_name": default_model, "head_sizes": [], "dropout": 0.0}
    model = build_model(info["model_name"], info["head_sizes"], info["dropout"], pretrained=False)
    model.load_state_dict(torch.load(MODELS_DIR / f"{run_name}.pt", map_location=device))
    return model.to(device).eval()
