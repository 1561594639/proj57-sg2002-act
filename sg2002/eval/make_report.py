#!/usr/bin/env python3
# 读 eval/actions_nN.npz, 生成三方对比 markdown 报告。
# 用法: python3 make_report.py <npz> <out.md>
import sys, numpy as np

npz = sys.argv[1]; out = sys.argv[2]
d = np.load(npz, allow_pickle=True)
frames = [str(f) for f in d["frames"]]
py, ox, cv = d["py"], d["onnx"], d["cvi"]

aq01 = np.array([-0.1, 0.0, 0.0], np.float32)
aq99 = np.array([0.2, 0.2, 0.0], np.float32)

def lr_diff(a):
    l = (a[0] + 1) * 0.5 * (aq99[0] - aq01[0]) + aq01[0]
    r = (a[1] + 1) * 0.5 * (aq99[1] - aq01[1]) + aq01[1]
    return l - r

py_d = np.array([lr_diff(a) for a in py])
ox_d = np.array([lr_diff(a) for a in ox])
cv_d = np.array([lr_diff(a) for a in cv])

def metrics(a, b):
    da = np.array([lr_diff(x) for x in a]); db = np.array([lr_diff(x) for x in b])
    agree = np.mean(np.sign(da) == np.sign(db))
    corr = np.corrcoef(da, db)[0, 1]
    return agree, corr, np.mean(np.abs(da - db)), np.max(np.abs(da - db)), \
           np.mean(np.abs(a - b)), np.max(np.abs(a - b))

L = []
L.append("# ACT 三方对比报告（%d 帧）\n" % len(frames))
L.append("在同一套输入（`state=(0,0)`，单帧）下对比三方首步动作的判向与数值：\n")
L.append("- **PyTorch 原始**：`model.pt`，`infer_cvae=True`（固定 seed 可复现）")
L.append("- **确定性 ONNX**：`act.onnx`（烘焙 latent，fp32）")
L.append("- **BF16 cvimodel**：`act_bf16.cvimodel`（cmodel 模拟推理）\n")
L.append("判向 = 反归一化后 `left_vel − right_vel` 的符号（正=右，负=左），与 "
         "`tools/host_ort_reference.py` / `results/accuracy_eval.md` 完全一致。\n")

L.append("## 总体指标\n")
L.append("| 对比 | 判向一致率 | diff 相关系数 | diff MAE | diff Max | action MAE | action Max |")
L.append("|---|---|---|---|---|---|---|")
for label, a, b in [
    ("BF16 cvimodel vs 确定性ONNX（纯量化）", cv, ox),
    ("BF16 cvimodel vs PyTorch原始（部署总差异）", cv, py),
    ("确定性ONNX vs PyTorch原始（latent烘焙）", ox, py),
]:
    ag, cor, mae_d, max_d, mae_a, max_a = metrics(a, b)
    L.append(f"| {label} | {ag*100:.1f}% | {cor:.5f} | {mae_d:.5f} | {max_d:.5f} | {mae_a:.5f} | {max_a:.5f} |")
L.append("")

L.append("## 逐帧明细\n")
L.append("| frame | PyTorch diff | ONNX diff | BF16 diff | Py→ONNX | Py→BF16 |")
L.append("|---|---|---|---|---|---|")
for i, f in enumerate(frames):
    so = "✅" if np.sign(py_d[i]) == np.sign(ox_d[i]) else "❌"
    sc = "✅" if np.sign(py_d[i]) == np.sign(cv_d[i]) else "❌"
    L.append(f"| {f} | {py_d[i]:+.5f} | {ox_d[i]:+.5f} | {cv_d[i]:+.5f} | {so} | {sc} |")
L.append("")

# 三方判向完全一致的帧数
all3 = np.mean((np.sign(py_d) == np.sign(ox_d)) & (np.sign(py_d) == np.sign(cv_d)))
L.append(f"## 结论\n")
L.append(f"- 三方判向**完全一致**的帧：{int(all3*len(frames))}/{len(frames)}。")
L.append(f"- BF16 cvimodel 与原 PyTorch 模型的判向一致率 **{metrics(cv,py)[0]*100:.1f}%**，"
         f"diff 相关系数 **{metrics(cv,py)[1]:.4f}**，action MAE 仅 **{metrics(cv,py)[4]:.4f}**。")
L.append(f"- 纯 BF16 量化引入的额外误差极小（cvimodel vs ONNX：action MAE {metrics(cv,ox)[4]:.4f}）。")
L.append("\n> cvimodel 走 cmodel 在 x86 上逐条模拟 cv181x TPU 指令，单帧约 17s；真板推理会快得多。")

with open(out, "w") as f:
    f.write("\n".join(L))
print("wrote", out)
print("\n".join(L[:30]))
