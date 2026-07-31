#!/usr/bin/env python3
# 从 model.pt 导出【确定性】fp32 ONNX，供 TPU-MLIR 转 cvimodel。
#
# 为什么这样导出：
#   modeling_act.forward 在推理时若 infer_cvae=True 会走 torch.randn 分支，
#   导出后产生 RandomNormalLike 算子，TPU-MLIR 不支持。
#   这里把 CVAE latent 烘焙成常量（用 checkpoint 里存的 latent 均值，并去掉采样噪声），
#   使整个图完全确定、无 Random 节点。
#
# 输入：image[1,3,224,224] + state[1,2]   （4维 image 对 TPU 友好；内部 unsqueeze 成 5 维）
# 输出：action[1,8,3]
import sys
import torch

sys.path.insert(0, "/proj57_code")
from act.configuration_act import ACTConfig  # noqa: E402
from act.modeling_act import ACTModel  # noqa: E402

CKPT = "/proj57_code/output/train/model.pt"
OUT = "/workspace/act.onnx"


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ACTConfig(**ckpt["config"])
    model = ACTModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 1) 烘焙确定性 latent：用 checkpoint 统计的 latent 均值，去掉采样噪声。
    if ckpt.get("inference_latent_mu") is not None:
        model.set_inference_latent(
            ckpt["inference_latent_mu"], ckpt["inference_latent_log_sigma"]
        )
    # 把重参数化采样替换为“取均值”，消除 torch.randn / RandomNormalLike。
    model._sample_latent = lambda mu, log_sigma_x2: mu

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image, state):
            img5 = image.unsqueeze(1)  # [1,3,224,224] -> [1,1,3,224,224]
            return self.m(img5, state, action_target=None, infer_cvae=True)["action"]

    wrap = Wrap(model).eval()
    img = torch.zeros(1, 3, 224, 224)
    state = torch.zeros(1, cfg.state_dim)  # [1,2]
    with torch.no_grad():
        out = wrap(img, state)
    print("pytorch output shape:", tuple(out.shape))

    # 2) 导出
    torch.onnx.export(
        wrap, (img, state), OUT,
        input_names=["image", "state"], output_names=["action"],
        opset_version=17, do_constant_folding=True,
    )
    print("exported ->", OUT)

    # 3) 验证无 Random 节点
    import onnx
    m = onnx.load(OUT)
    onnx.checker.check_model(m)
    ops = {n.op_type for n in m.graph.node}
    rand = [o for o in ops if "Random" in o]
    print("node count:", len(m.graph.node))
    print("Random ops:", rand or "NONE  ✅")
    assert not rand, f"random ops remain: {rand}"

    # 4) ONNX vs PyTorch 数值一致性
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
        np_out = sess.run(None, {"image": img.numpy(), "state": state.numpy()})[0]
        diff = float(np.abs(np_out - out.numpy()).max())
        print(f"onnx vs pytorch max abs diff: {diff:.3e}  ({'OK' if diff < 1e-4 else 'CHECK'})")
    except Exception as e:
        print("onnxruntime check skipped:", e)


if __name__ == "__main__":
    main()
