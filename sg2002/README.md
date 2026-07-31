# ACT 模型导出到 SG2002 BF16 cvimodel（复现指南）

把 PyTorch 训练的 ACT 模型 `model.pt` 转换为 Sophgo SG2002（CV181x）NPU 可运行的 **BF16 `.cvimodel`**。

> 已验证环境：`tpuc_final` 容器（sophgo/tpuc_dev:**v3.4**），2026-07-31。

## 流程

```text
model.pt
  ─[export_deterministic.py]→ act.onnx        确定性 fp32 ONNX（无 Random 算子）
  ─[model_transform.py]─────→ act.mlir         TPU-MLIR top 层
  ─[model_deploy.py BF16]───→ act_bf16.cvimodel ★ 部署到板子的最终模型
```

## 前置条件

### 1. 容器与工具链（Sophgo TPU-MLIR 开发镜像）

需要 Sophgo `tpuc_dev` 镜像（**v3.4**）。镜像 tarball ~2GB，**不随仓库分发**，从官方获取后加载：

```bash
# ① 获取 tpuc_dev_v3.4.tar.gz（任选其一）
#    - Sophgo TPU-MLIR: https://github.com/sophgo/tpu-mlir （README/Releases 指引）
#    - 或 Sophgo 文档站 doc.sophgo.com → CV180x/CV181x → TPU 下载
# ② 加载镜像
docker load -i tpuc_dev_v3.4.tar.gz
docker images | grep tpuc          # 确认 sophgo/tpuc_dev:v3.4

# ③ 起容器，挂载 proj57(源码+model.pt) 与 sg2002(工作目录)
docker run --name tpuc_final -d \
  -v "$PWD/proj57":/proj57_code \
  -v "$PWD/sg2002":/workspace \
  sophgo/tpuc_dev:v3.4 tail -f /dev/null

# ④ 进容器验证（工具链已预装进 PATH，无需 source）
docker exec -it -w /workspace tpuc_final bash
which model_transform.py model_deploy.py run_calibration.py   # → /usr/local/bin
python3 -c "import torch,onnx,torchvision;print(torch.__version__,onnx.__version__)"
```

工具链版本：`torch 2.1.0+cpu`、`onnx 1.14.1`、`torchvision 0.16.0+cpu`。
转换命令 `model_transform.py` / `model_deploy.py` / `run_calibration.py` 均在 `/usr/local/bin`。

### 2. 目录映射

| 主机 | 容器 | 内容 |
|---|---|---|
| `proj57/` | `/proj57_code` | `act/` 源码、`output/train/model.pt` |
| `sg2002/` | `/workspace` | 导出 / 转换工作目录、产物 |

> `export_deterministic.py` 内硬编码 `sys.path.insert(0, "/proj57_code")` 与
> `CKPT = "/proj57_code/output/train/model.pt"`。若挂载路径不同，改这两处即可。
> 若没有 `model.pt`：`curl -L -o /proj57_code/output/train/model.pt \
> https://huggingface.co/bobodai/proj57_model/resolve/main/model.pt`

### 3. 模型配置（从 checkpoint 读出）

`state_dim=2, action_dim=3, action_chunk_size=8, hidden_dim=512, latent_dim=32,
use_cvae=true, 4 enc / 4 dec layers, 8 heads, 1 camera, 224×224`。
输入 `image[1,3,224,224] + state[1,2]`，输出 `action[1,8,3]`。

---

## 复现步骤

进入容器工作目录（之后所有命令在 `/workspace` 内执行）：

```bash
docker exec -it -w /workspace tpuc_final bash
```

### 步骤 1：导出确定性 ONNX

```bash
python3 export_deterministic.py
```

**预期输出：**

```text
pytorch output shape: (1, 8, 3)
Random ops: NONE  ✅
onnx vs pytorch max abs diff: 2.3e-06  (OK)
```

**为什么必须「确定性导出」（核心坑）：**
ACT 是 CVAE，推理时 `infer_cvae=True` 会走 `torch.randn` 采样（见
`proj57/act/modeling_act.py` 的 forward），导出后产生 `RandomNormalLike` 算子，
而 **TPU-MLIR 不支持该算子**，`model_transform.py` 会直接失败。
之前 sg2002 目录下那批 `act_model*.onnx / act_clean*.onnx` 全部因此无法转换。

`export_deterministic.py` 的解法（运行时绕过，**不改动模型源码**）：

1. 用 checkpoint 里存的 `inference_latent_mu` 调 `set_inference_latent`（实测均值 ≈ 0）；
2. `model._sample_latent = lambda mu, log_sigma_x2: mu` —— 去掉采样噪声，把 latent 烘焙成常量；
3. 对外用 4 维 `image[1,3,224,224]`，内部 `unsqueeze(1)` 还原成模型期望的 5 维。

→ 整张图完全确定、无 `Random` 节点，且数值与原模型接近（判向符号一致率 95%）。

### 步骤 2：ONNX → MLIR

```bash
model_transform.py \
  --model_name act \
  --model_def act.onnx \
  --input_shapes '[[1,3,224,224],[1,2]]' \
  --mlir act.mlir
```

**预期：** 末行 `Mlir file generated:act.mlir`（中间会打印大量 `MatMul/Conv/Reshape succeed!`）。

### 步骤 3：MLIR → BF16 cvimodel

```bash
model_deploy.py \
  --mlir act.mlir \
  --chip cv181x \
  --quantize BF16 \
  --model act_bf16.cvimodel
```

**预期：** 末行 `codegen=...model_file=act_bf16.cvimodel ... [Success]`。

### 步骤 4：验证（simulator 推理 + 与 fp32 对比）

```bash
python3 verify_cvimodel.py
```

**预期：**

```text
cvimodel output key: action_Add_f32  shape: (1, 8, 3)
max abs diff (bf16 vs fp32): 0.0092
same direction sign: True
```

> `model_runner.py` 在 debug 模式会输出几十个中间层张量，**真正的输出名是
> `action_Add_f32`**，原始形状 `(1,8,3,1)`（TPU 加了尾部维），脚本里 `reshape` 回 `(1,8,3)` 再对比。

---

## 产物

| 文件 | 大小 | 说明 |
|---|---|---|
| `act_bf16.cvimodel` | 99 MB | ★ 部署到 SG2002 的最终 BF16 模型 |
| `act.onnx` | 203 MB | 确定性 fp32 ONNX（中间产物，有脚本可重建，可删） |
| `act.mlir` | 114 KB | TPU-MLIR top 层（INT8 转换的起点，建议保留） |

## 关键技术点 / 常见坑

1. **`RandomNormalLike`**：必须用确定性导出（步骤 1），否则 `model_transform` 失败。
2. **4 维 image**：用 `[1,3,224,224]`，不要用 5 维 `[1,1,3,224,224]`（TPU 前端不友好）。
3. **静态 shape**：固定 `batch=1`，**不要**用 `dynamic_axes`。
4. **BF16 优先**：先 BF16 拿正确性基线，再考虑 INT8（ACT 对量化敏感）。
5. **输出张量命名**：取 `action_Add_f32`，注意去掉尾部维。

## 上板推理注意

- **预处理**（须与训练一致）：JPEG → 双线性缩放 224×224 → ImageNet 归一化 → NCHW；
  `state` 归一化到 `[-1,1]`。可参考 `proj57/src` 的 Rust 实现（tract 路线已验证）。
- **设备**：`/dev/cvi-tpu0` + `/dev/ion`（ION 生命周期已修复，连续推理已验证）。
- **输出后处理**：`action_Add_f32` 形状 `(1,8,3,1)` → 去尾部维得 `[left_vel, right_vel, gripper] × 8 步`；
  判向取首步 `left_vel − right_vel` 的符号（正=右，负=左）。

## 后续：INT8（可选）

`calibration/` 已备图像校准集，但 `state` 输入的校准值需补充（现 npz 只含 image）。

```bash
run_calibration.py act.mlir \
  --dataset calibration/calibration_data.npz \
  --input_num 100 -o cali_table

model_deploy.py \
  --mlir act.mlir --chip cv181x --quantize INT8 \
  --calibration_table cali_table \
  --model act_int8.cvimodel
```

> 全 INT8 可能破坏 `left−right` 接近 0 的帧判向；必要时改混合精度
> （卷积 backbone INT8 + Transformer/action head BF16）。BF16 基线稳定后再做。

## 目录结构

```text
sg2002/
├── act_bf16.cvimodel      # ★ 部署产物
├── act.onnx               # 确定性 fp32 ONNX
├── act.mlir               # TPU-MLIR top mlir
├── export_deterministic.py
├── verify_cvimodel.py
├── calibration/           # INT8 校准数据
├── generate_calibration.py
├── deploy/  models/       # 空（预留）
└── README.md              # 本文档
```
