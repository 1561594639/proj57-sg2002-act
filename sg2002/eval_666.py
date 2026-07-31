#!/usr/bin/env python3
# 在 666 帧上三方对比：PyTorch 原始(infer_cvae=True) / 确定性 ONNX / BF16 cvimodel。
# 预处理与判向完全对齐 tools/host_ort_reference.py 与 results/accuracy_eval.md。
# 用法: python3 eval_666.py [N]   (N 默认 666; 先用小 N smoke test)
import sys, os, time, glob, importlib
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms

N = int(sys.argv[1]) if len(sys.argv) > 1 else 666

sys.path.insert(0, "/proj57_code")                              # act 源码
sys.path.insert(0, "/usr/local/lib/python3.10/dist-packages/tpu_mlir/python")  # utils + pyruntime_cvi

FRAMES_DIR = "/proj57_code/output/dataset/videos/observation.images.fpv/chunk-000"
CKPT = "/proj57_code/output/train/model.pt"
ONNX = "/workspace/act.onnx"
CVI = "/workspace/act_bf16.cvimodel"
OUT_DIR = Path("/workspace/eval"); OUT_DIR.mkdir(exist_ok=True)

# 预处理参数（与 host_ort_reference.py 完全一致）
q01 = np.array([-0.079, 0.0], np.float32); q99 = np.array([0.2, 0.2], np.float32)
aq01 = np.array([-0.1, 0.0, 0.0], np.float32); aq99 = np.array([0.2, 0.2, 0.0], np.float32)
TF = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
STATE = (2 * (np.zeros(2, np.float32) - q01) / np.where(q99 - q01 == 0, 1e-8, q99 - q01) - 1
         ).astype(np.float32).reshape(1, 2)

def preprocess(frame_path):
    # [1,3,224,224] fp32 —— 确定性 ONNX 与 cvimodel 的输入
    return TF(Image.open(frame_path).convert("RGB")).unsqueeze(0).numpy().astype(np.float32)

def lr_diff(a):
    # a: 首步 [left,right,grip]（归一化空间）-> 反归一化后的 left-right
    left = (a[0] + 1) * 0.5 * (aq99[0] - aq01[0]) + aq01[0]
    right = (a[1] + 1) * 0.5 * (aq99[1] - aq01[1]) + aq01[1]
    return left - right

frames = sorted(glob.glob(FRAMES_DIR + "/frame_*.jpg"))[:N]
print(f"frames: {len(frames)}  state={STATE}")

# ---------- 1. PyTorch 原始 (infer_cvae=True, 固定 seed 可复现) ----------
import torch
from act.configuration_act import ACTConfig
from act.modeling_act import ACTModel
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
m = ACTModel(ACTConfig(**ck["config"])); m.load_state_dict(ck["model_state_dict"]); m.eval()
if ck.get("inference_latent_mu") is not None:
    m.set_inference_latent(ck["inference_latent_mu"], ck["inference_latent_log_sigma"])
torch.manual_seed(0)
py = np.zeros((len(frames), 3), np.float32)
t0 = time.time()
with torch.no_grad():
    for i, f in enumerate(frames):
        img4 = preprocess(f)
        img5 = torch.from_numpy(img4).unsqueeze(1)            # [1,1,3,224,224]
        out = m(img5, torch.from_numpy(STATE), None, infer_cvae=True)["action"][0, 0].numpy()
        py[i] = out
print(f"[pytorch ] {len(frames)} frames  {time.time()-t0:.1f}s")

# ---------- 2. 确定性 ONNX (act.onnx, 烘焙 latent) ----------
import onnxruntime as ort
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
ox = np.zeros((len(frames), 3), np.float32)
t0 = time.time()
for i, f in enumerate(frames):
    ox[i] = sess.run(None, {"image": preprocess(f), "state": STATE})[0][0, 0]
print(f"[onnx    ] {len(frames)} frames  {time.time()-t0:.1f}s")

# ---------- 3. BF16 cvimodel (加载一次, 循环 forward) ----------
from utils.lowering import lowering, bf16_to_fp32
pyruntime = importlib.import_module("pyruntime_cvi")
cvi_model = pyruntime.Model(CVI, output_all_tensors=False)
net = cvi_model
in_names = [i.name for i in net.inputs]
print("[cvi     ] inputs:", [(i.name, tuple(i.data.shape), i.dtype) for i in net.inputs])
print("[cvi     ] outputs:", [(o.name, tuple(o.data.shape), o.dtype) for o in net.outputs])

def cvi_infer(img4, st):
    for nin in net.inputs:
        x = img4 if "image" in nin.name.lower() else st
        nin.data.reshape(-1)[:np.prod(x.shape)] = lowering(
            x, pdtype=nin.dtype, pshape=x.shape,
            pzero_point=nin.qzero_point, pscale=nin.qscale).flatten()
    net.forward()
    o = net.outputs[0]
    arr = np.array(bf16_to_fp32(o.data)) if o.dtype == "bf16" else np.array(o.data)
    return arr.reshape(-1)[:24].reshape(1, 8, 3)[0, 0]

cv = np.zeros((len(frames), 3), np.float32)
t0 = time.time()
for i, f in enumerate(frames):
    cv[i] = cvi_infer(preprocess(f), STATE)
    if i % 50 == 0:
        print(f"  cvi {i}/{len(frames)}  {time.time()-t0:.1f}s")
print(f"[cvi bf16] {len(frames)} frames  {time.time()-t0:.1f}s")

# ---------- 存中间结果 ----------
names = [Path(f).stem for f in frames]
np.savez(OUT_DIR / f"actions_n{len(frames)}.npz",
         frames=np.array(names), state=STATE, py=py, onnx=ox, cvi=cv)
print("saved ->", OUT_DIR / f"actions_n{len(frames)}.npz")

# ---------- 统计 ----------
def stats(a, b, label):
    d_a = np.array([lr_diff(x) for x in a])
    d_b = np.array([lr_diff(x) for x in b])
    sign_a = np.sign(d_a); sign_b = np.sign(d_b)
    agree = np.mean(sign_a == sign_b)
    corr = np.corrcoef(d_a, d_b)[0, 1]
    mae_d = np.mean(np.abs(d_a - d_b)); max_d = np.max(np.abs(d_a - d_b))
    mae_a = np.mean(np.abs(a - b)); max_a = np.max(np.abs(a - b))
    print(f"\n=== {label} ===")
    print(f"  判向符号一致率: {agree*100:.1f}%")
    print(f"  diff 相关系数 : {corr:.5f}")
    print(f"  diff MAE/Max  : {mae_d:.5f} / {max_d:.5f}")
    print(f"  action MAE/Max: {mae_a:.5f} / {max_a:.5f}")

print("\n========== 对比结果 ==========")
stats(ox, cv, "BF16 cvimodel  vs  确定性ONNX(fp32)   [纯量化差异]")
stats(py, cv, "BF16 cvimodel  vs  PyTorch原始(采样)  [部署总差异]")
stats(py, ox, "确定性ONNX      vs  PyTorch原始(采样)  [latent烘焙差异]")
