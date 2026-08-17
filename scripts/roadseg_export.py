"""One-time ONNX export of the road-segmentation model for road gating.

Exports nvidia/segformer-b2-finetuned-cityscapes-1024-1024 (bake-off winner,
2026-08-17, on real DELLFY M95 frames — see goals/2026-08-17-road-gating-LEDGER.md)
to models/roadseg_segformer_b2.onnx with a fixed 1x3x512x512 input, matching the
SegformerImageProcessor default the bake-off ran with.

The app itself never imports transformers — run this from a throwaway env:
    uv venv --python 3.12 exp-env && uv pip install --python exp-env torch transformers onnx
    exp-env/Scripts/python scripts/roadseg_export.py
"""

from pathlib import Path

import torch
from transformers import SegformerForSemanticSegmentation

MODEL_ID = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
INPUT_SIZE = 512  # SegformerImageProcessor default; bake-off evidence resolution
OUT_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "roadseg_segformer_b2.onnx"
)


def main():
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
    model.eval()

    class LogitsOnly(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values):
            return self.inner(pixel_values=pixel_values).logits

    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        LogitsOnly(model),
        (dummy,),
        str(OUT_PATH),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
    )

    # The dynamo exporter writes weights to a sidecar .data file; consolidate
    # into one self-contained .onnx so the models-dir drop-in is a single file.
    import onnx

    m = onnx.load(str(OUT_PATH))
    data_file = OUT_PATH.with_suffix(".onnx.data")
    onnx.save(m, str(OUT_PATH), save_as_external_data=False)
    if data_file.exists():
        data_file.unlink()

    size_mb = OUT_PATH.stat().st_size / 1e6
    print(f"exported {OUT_PATH} ({size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
