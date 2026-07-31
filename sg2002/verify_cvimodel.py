#!/usr/bin/env python3
# 用 simulator 跑 act_bf16.cvimodel, 与 fp32 ONNX 对比, 验证 cvimodel 有效且 BF16 精度可接受。
import numpy as np
import subprocess
import onnxruntime as ort

rng = np.random.RandomState(0)
img = rng.randn(1, 3, 224, 224).astype(np.float32)
state = rng.randn(1, 2).astype(np.float32)
np.savez("/workspace/input.npz", image=img, state=state)

# fp32 参考
o = ort.InferenceSession("/workspace/act.onnx", providers=["CPUExecutionProvider"]).run(
    None, {"image": img, "state": state}
)[0]

# cvimodel simulator 推理
subprocess.run(
    ["model_runner.py", "--input", "/workspace/input.npz",
     "--model", "/workspace/act_bf16.cvimodel", "--output", "/workspace/bf16_out.npz"],
    check=True,
)
b = np.load("/workspace/bf16_out.npz")
# model_runner 会输出大量中间张量; 最终 action 输出名为 action_Add_f32, shape (1,8,3,1)
# TPU 给张量加了个尾部维, reshape 回 (1,8,3) 再与 fp32 对比。
key = "action_Add_f32" if "action_Add_f32" in b.files else \
      [k for k in b.files if k.startswith("action")][-1]
bout = b[key].reshape(o.shape)
print("cvimodel output key:", key, "shape:", bout.shape)
print("fp32 action[0,0] (l,r,grip):", o[0, 0])
print("bf16 action[0,0] (l,r,grip):", bout[0, 0])
print("fp32 left-right:", o[0, 0, 0] - o[0, 0, 1])
print("bf16 left-right:", bout[0, 0, 0] - bout[0, 0, 1])
print("max abs diff (bf16 vs fp32):", float(np.abs(o - bout).max()))
print("same direction sign:", bool(np.sign(o[0,0,0]-o[0,0,1]) == np.sign(bout[0,0,0]-bout[0,0,1])))
