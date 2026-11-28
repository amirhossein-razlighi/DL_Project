"""Model factory: build_model(cfg, tab_dim)."""
from src.models.fusion import FiLMFusion, LateFusion, TabularMLP
from src.models.image_models import ImageRegressor
from src.models.late_fusion_plr import LateFusionPLR


def build_model(cfg, tab_dim=None, pretrained=None):
    """cfg is the (nested) config dict. `pretrained` overrides cfg['model']['pretrained']
    (load_checkpoint passes False so no weights are downloaded)."""
    m = cfg["model"]
    t = m["type"]
    size = cfg["data"]["image_size"]
    pre = m.get("pretrained", False) if pretrained is None else pretrained
    hidden, drop = m.get("head_hidden", 256), m.get("dropout", 0.1)
    if t == "resnet18":
        return ImageRegressor(m.get("backbone", "resnet18"), pre, size, hidden, drop)
    if t == "timm_backbone":
        return ImageRegressor(m["backbone"], pre, size, hidden, drop)
    if t == "late_fusion":
        return LateFusion(m["backbone"], pre, size, tab_dim, hidden, drop,
                          image_dropout=m.get("image_dropout", 0.0))
    if t == "late_fusion_plr":  # tab_meta (vocab sizes) is written into the cfg by src/train.py
        return LateFusionPLR(m["backbone"], pre, size, m["tab_meta"], hidden, drop,
                             image_dropout=m.get("image_dropout", 0.0), tab_d=m.get("tab_d", 16),
                             id_drop=m.get("id_drop", 0.4))
    if t == "film_fusion":
        return FiLMFusion(m["backbone"], pre, size, tab_dim, hidden, drop)
    if t == "tabular_mlp":
        return TabularMLP(tab_dim, dropout=drop)
    raise ValueError(f"unknown model.type {t!r}")
