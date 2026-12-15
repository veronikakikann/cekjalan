"""Export the five DINOv2-S checkpoints selected in Notebook V5 Dua."""

import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
import timm
import torch
from onnx import helper, numpy_helper
from torch import nn


class Probabilities(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return self.model(pixels).sigmoid()


def compress_weights(model, mode):
    """Store linear weights compactly while keeping float32 computation."""
    graph = model.graph
    weights = {
        node.input[1]
        for node in graph.node
        if node.op_type == "MatMul" and len(node.input) == 2
    }
    restored = []
    for weight in list(graph.initializer):
        if weight.name not in weights or len(weight.dims) != 2 or min(weight.dims) < 32:
            continue
        name = weight.name
        matrix = numpy_helper.to_array(weight)
        if mode == "int8":
            scales = np.maximum(np.abs(matrix).max(axis=0) / 127, np.finfo(np.float32).tiny)
            packed = np.clip(np.rint(matrix / scales), -127, 127).astype(np.int8)
            graph.initializer.append(numpy_helper.from_array(scales, name + ".scales"))
            restored.append(helper.make_node(
                "DequantizeLinear", [name + ".packed", name + ".scales"], [name], axis=1,
            ))
        else:
            packed = matrix.astype(np.float16)
            restored.append(helper.make_node(
                "Cast", [name + ".packed"], [name], to=onnx.TensorProto.FLOAT,
            ))
        weight.CopyFrom(numpy_helper.from_array(packed, name + ".packed"))
    original = [copy.deepcopy(node) for node in graph.node]
    del graph.node[:]
    graph.node.extend(restored + original)
    onnx.checker.check_model(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, help="Folder containing the five Kaggle .pt checkpoints")
    parser.add_argument("destination", type=Path, help="Output directory for the five .onnx models")
    parser.add_argument("--weights", choices=["int8", "float16", "float32"], default="int8")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    timm.layers.set_fused_attn(False)
    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m", pretrained=False,
        img_size=224, num_classes=4, drop_rate=0.18318092164684585,
    )
    wrapper = Probabilities(model).eval()
    config = timm.data.resolve_data_config({}, model=model)
    print(f"RGB mean={config['mean']} std={config['std']}", flush=True)
    pixels = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    for fold in range(5):
        checkpoint = args.checkpoints / f"model_DINOv2-S_fold{fold}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        output = args.destination / f"dinov2-s-fold{fold}.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                wrapper, pixels, str(output), input_names=["pixels"],
                output_names=["probabilities"], opset_version=17, dynamo=False,
            )
        if args.weights != "float32":
            graph = onnx.load(output)
            compress_weights(graph, args.weights)
            onnx.save(graph, output)
        print(f"{output.name}: {output.stat().st_size / 1_000_000:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
