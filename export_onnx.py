# -*- coding: utf-8 -*-
"""把训练好的 best.pt 导出为 ONNX（供浏览器内 onnxruntime-web 推理使用）。
输出: web_demo/assets/best.onnx ，输入尺寸 416x416，已解码为 [1, N, 11]。"""
import torch
from pathlib import Path
from models.experimental import attempt_load
from models.yolo import Detect

IMGSZ = 416
WEIGHTS = "runs/train/weights/best.pt"
OUT = Path("web_demo/assets/best.onnx")
OUT.parent.mkdir(parents=True, exist_ok=True)

model = attempt_load(WEIGHTS, device="cpu", inplace=True, fuse=True)
model.eval()
names = model.names
print("classes:", names)

for m in model.modules():
    if isinstance(m, Detect):
        m.inplace = False
        m.dynamic = False
        m.export = True

im = torch.zeros(1, 3, IMGSZ, IMGSZ)
# 预热并确认输出形状
y = model(im)
out = y[0] if isinstance(y, (list, tuple)) else y
print("output shape:", tuple(out.shape))

# 删除可能残留的外部权重文件
for p in [OUT, OUT.with_suffix(".onnx.data")]:
    if p.exists():
        p.unlink()

torch.onnx.export(
    model, im, str(OUT),
    opset_version=12,
    input_names=["images"],
    output_names=["output"],
    do_constant_folding=True,
    dynamic_axes=None,
    dynamo=False,           # 使用传统 TorchScript 导出器：单文件、ort-web 兼容性好
)
print("saved:", OUT, "size(MB):", round(OUT.stat().st_size / 1e6, 2))

# 校验：单文件、无外部依赖、可被 onnxruntime 加载
import onnx, numpy as np, onnxruntime as rt
m = onnx.load(str(OUT))
onnx.checker.check_model(m)
sess = rt.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
o = sess.run(None, {"images": np.zeros((1, 3, IMGSZ, IMGSZ), np.float32)})
print("onnxruntime OK, output:", o[0].shape)
print("has external data file:", OUT.with_suffix(".onnx.data").exists())
