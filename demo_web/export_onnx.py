"""Export the demo models to ONNX for in-browser inference (onnxruntime-web).

Writes to demo_web/build/:
  clip_b32_visual_fp32.onnx   open_clip ViT-B/32 image tower + L2 norm: [N,3,224,224] -> [N,512]
  clip_b32_visual_fp16.onnx   weights stored as fp16, Cast to fp32 at load (compute fp32): the shipped encoder, ~176 MB
  clip_b32_visual_w8.onnx     weight-only per-channel int8 (DequantizeLinear), ~89 MB, ~1-2% median price error
  clip_b32_visual_int8.onnx   dynamic (activation) int8, reference only: poor parity, not shipped
  head_photo_only.onnx        embedding [N,512] (L2-normalised CLIP) -> log price [N]
  head_photo_mileage_year.onnx  embedding [N,512] + [N,2] (log1p(mileage), year) -> log price [N]
  meta.json                   test MAPEs, limits, CLIP mean/std (read by docs/assets/js/demo.js)
The heads include the embedding / mileage-year standardisation and the y_mean offset, so the browser only has to
compute log1p(mileage), feed the raw year, and take exp() of the output.

Run: uv run --with onnx --with onnxruntime python demo_web/export_onnx.py
"""
import json
import os
import sys

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from src.models.probes import MLP  # noqa: E402

BUILD = os.path.join(HERE, "build")
PROBE_DIR = os.path.join(ROOT, "checkpoints/demo")
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


class Visual(nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.clip = clip

    def forward(self, x):
        return nn.functional.normalize(self.clip.encode_image(x).float(), dim=-1)


class Head(nn.Module):
    """Raw (L2-normalised) embedding [+ raw (log1p mileage, year)] -> log price, same maths as demo/app.py."""

    def __init__(self, mlp, y_mean, emb_mean, emb_std, my_mean=None, my_std=None):
        super().__init__()
        self.mlp, self.y_mean = mlp, float(y_mean)
        self.register_buffer("em", torch.tensor(emb_mean, dtype=torch.float32))
        self.register_buffer("es", torch.tensor(emb_std, dtype=torch.float32))
        self.use_my = my_mean is not None
        if self.use_my:
            self.register_buffer("mm", torch.tensor(my_mean, dtype=torch.float32))
            self.register_buffer("ms", torch.tensor(my_std, dtype=torch.float32))

    def forward(self, emb, my=None):
        x = (emb - self.em) / self.es
        if self.use_my:
            x = torch.cat([x, (my - self.mm) / self.ms], dim=1)
        return self.mlp(x) + self.y_mean


def load_heads():
    heads, metas = {}, {}
    po = json.load(open(os.path.join(PROBE_DIR, "photo_only.json")))
    for name in ("photo_only", "photo_mileage_year"):
        meta = json.load(open(os.path.join(PROBE_DIR, f"{name}.json")))
        ck = torch.load(os.path.join(PROBE_DIR, f"{name}.pt"), map_location="cpu")
        mlp = MLP(meta["d_in"], meta["hidden"], meta["dropout"])
        mlp.load_state_dict(ck["state_dict"])
        mlp.eval()
        # demo/app.py standardises the embedding with the photo_only stats for both heads (they are identical).
        my = (meta["my_mean"], meta["my_std"]) if name == "photo_mileage_year" else (None, None)
        heads[name] = Head(mlp, ck["y_mean"], po["emb_mean"], po["emb_std"], *my).eval()
        metas[name] = meta
    return heads, metas


def export(model, args, path, input_names):
    torch.onnx.export(model, args, path, opset_version=17, input_names=input_names, output_names=["out"],
                      dynamic_axes={k: {0: "batch"} for k in input_names + ["out"]}, dynamo=False)
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB)")


def weight_only_int8(src, dst, min_elems=4096, skip=lambda node_name: False):
    """Per-output-channel symmetric int8 weight-only quantisation: every large MatMul / Conv weight is stored as int8
    + fp32 scales and dequantised (DequantizeLinear) at load time. Activations stay fp32, so unlike dynamic
    activation quantisation (cosine ~0.89 on this CLIP tower, outlier activations) accuracy is preserved."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    use = {}  # initializer name -> (op_type, input index)
    for n in g.node:
        for k, name in enumerate(n.input):
            if name in inits:
                use.setdefault(name, []).append((n.op_type, k, n.name))
    new_nodes, drop = [], set()
    for name, uses in use.items():
        w = numpy_helper.to_array(inits[name])
        if w.dtype != np.float32 or w.size < min_elems or any(skip(nm) for _, _, nm in uses):
            continue
        if all(op == "MatMul" and k == 1 for op, k, _ in uses) and w.ndim == 2:
            axis = 1  # [K, N]: one scale per output column
        elif all(op == "Conv" and k == 1 for op, k, _ in uses):
            axis = 0  # [Cout, ...]
        else:
            continue
        red = tuple(i for i in range(w.ndim) if i != axis)
        scale = np.maximum(np.abs(w).max(axis=red), 1e-12) / 127.0
        shape = [-1 if i == axis else 1 for i in range(w.ndim)]
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
        new_nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_scale"], [name], axis=axis,
                                          name=name + "_dq"))
        g.initializer.append(numpy_helper.from_array(q, name + "_q"))
        g.initializer.append(numpy_helper.from_array(scale.astype(np.float32), name + "_scale"))
        drop.add(name)
    keep = [i for i in g.initializer if i.name not in drop]
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new_nodes + nodes)  # dequantise nodes first keeps the graph topologically sorted
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"wrote {dst} ({os.path.getsize(dst) / 1e6:.2f} MB, {len(drop)} weights quantised)")


def weight_fp16(src, dst, min_elems=1024):
    """Store large float32 weights as float16 and Cast them back to float32 at load time (compute stays fp32)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(src)
    g = m.graph
    new_nodes, keep, n_cast = [], [], 0
    for init in g.initializer:
        w = numpy_helper.to_array(init)
        if w.dtype == np.float32 and w.size >= min_elems and np.abs(w).max() < 6e4:
            keep.append(numpy_helper.from_array(w.astype(np.float16), init.name + "_f16"))
            new_nodes.append(helper.make_node("Cast", [init.name + "_f16"], [init.name], to=TensorProto.FLOAT,
                                              name=init.name + "_cast"))
            n_cast += 1
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new_nodes + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"wrote {dst} ({os.path.getsize(dst) / 1e6:.2f} MB, {n_cast} weights stored as fp16)")


def main():
    import open_clip
    from onnxruntime.quantization import QuantType, quantize_dynamic

    os.makedirs(BUILD, exist_ok=True)
    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip.eval()
    fp32 = os.path.join(BUILD, "clip_b32_visual_fp32.onnx")
    export(Visual(clip).eval(), (torch.randn(2, 3, 224, 224),), fp32, ["image"])
    weight_fp16(fp32, os.path.join(BUILD, "clip_b32_visual_fp16.onnx"))
    weight_only_int8(fp32, os.path.join(BUILD, "clip_b32_visual_w8.onnx"))
    # dynamic (activation) int8 for reference only: poor parity on this model, not shipped
    out = os.path.join(BUILD, "clip_b32_visual_int8.onnx")
    quantize_dynamic(fp32, out, weight_type=QuantType.QUInt8)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB)")

    heads, metas = load_heads()
    export(heads["photo_only"], (torch.randn(2, 512),), os.path.join(BUILD, "head_photo_only.onnx"), ["emb"])
    export(heads["photo_mileage_year"], (torch.randn(2, 512), torch.randn(2, 2)),
           os.path.join(BUILD, "head_photo_mileage_year.onnx"), ["emb", "my"])

    m = metas["photo_mileage_year"]
    meta = {"clip_mean": CLIP_MEAN, "clip_std": CLIP_STD, "input_size": 224,
            "mape": {"photo_only": metas["photo_only"]["test_mape_by_ad"], "photo_mileage_year": m["test_mape_by_ad"]},
            "limits": {"mileage": [0, 300000], "year": [2000, 2018]},
            "my_mean": m["my_mean"], "my_std": m["my_std"],
            "note": "heads include standardisation and y_mean; output is log price (GBP, 2018). my input = [log1p(mileage), year]."}
    json.dump(meta, open(os.path.join(BUILD, "meta.json"), "w"), indent=1)
    print("wrote meta.json")


if __name__ == "__main__":
    main()
