import torch
import torch.nn.functional as F

from xai_bench.registry import METHODS


def _to_nchw(feat: torch.Tensor, cam_format: str) -> torch.Tensor:
    """Reshape a backbone's ``forward_features`` output to [B, C, H, W]."""
    if cam_format == "nchw":
        return feat
    if cam_format == "nhwc":                          # Swin: [B, H, W, C]
        return feat.permute(0, 3, 1, 2).contiguous()
    if cam_format in ("tokens_cls", "tokens_nocls"):  # classic ViT: [B, N, C]
        B, N, C = feat.shape
        start = 1 if cam_format == "tokens_cls" else 0
        n = N - start
        H = W = int(round(n ** 0.5))
        tokens = feat[:, start:start + H * W, :]
        return tokens.transpose(1, 2).reshape(B, C, H, W)
    raise ValueError(f"unknown cam_format '{cam_format}'")


def _cam_features(model_wrapper, inputs: torch.Tensor):
    """(features, logits), the features retaining their gradient.

    Uses timm's ``forward_features`` + ``forward_head`` so a single code path
    covers classic ViTs (token sequence), CNNs and MaxViT/MobileViT/EfficientViT
    (channels-first maps) and Swin (channels-last maps) without per-model hooks.
    """
    model = model_wrapper.model
    cam_format = getattr(model_wrapper, "cam_format", "nchw")
    if cam_format == "tokens_cls" and hasattr(model, "blocks"):
        # A class-token-pooled head reads only token 0, so the gradient on the
        # patch tokens of forward_features is exactly zero and the CAM is blank.
        # Use the standard ViT target instead: the input of the last block,
        # taken at its first LayerNorm, where patch tokens still reach the logit.
        grabbed = {}

        def hook(module, args, output):
            output.retain_grad()
            grabbed["feat"] = output
        handle = model.blocks[-1].norm1.register_forward_hook(hook)
        try:
            out = model(inputs)
        finally:
            handle.remove()
        return grabbed["feat"], out
    feat = model.forward_features(inputs)
    feat.retain_grad()
    return feat, model.forward_head(feat)


CAM_MODES = ("gradcam", "gradcam++", "layercam", "hirescam", "xgradcam")


def _generic_gradcam(model_wrapper, inputs: torch.Tensor, target: int,
                     plus_plus: bool = False, mode: str = "gradcam") -> torch.Tensor:
    """Architecture-agnostic gradient CAMs on the last feature map.

    mode: 'gradcam' (Selvaraju et al. 2017), 'gradcam++' (Chattopadhay et al. 2018),
    'layercam' (Jiang et al. 2021, element-wise positive-gradient weights),
    'hirescam' (Draelos & Carin 2020, element-wise gradient x activation),
    'xgradcam' (Fu et al. 2020, activation-normalized gradient weights).
    """
    if plus_plus:
        mode = "gradcam++"
    if mode not in CAM_MODES:
        raise ValueError(f"unknown CAM mode '{mode}'")
    cam_format = getattr(model_wrapper, "cam_format", "nchw")
    inputs = inputs.clone().detach().requires_grad_(True)
    model_wrapper.model.zero_grad(set_to_none=True)
    feat, out = _cam_features(model_wrapper, inputs)
    out[0, target].backward()

    A = _to_nchw(feat, cam_format)
    G = _to_nchw(feat.grad, cam_format)

    if mode == "gradcam":
        weights = G.mean(dim=(2, 3), keepdim=True)
    elif mode == "gradcam++":
        g2, g3 = G ** 2, G ** 3
        sum_act = A.sum(dim=(2, 3), keepdim=True)
        eps = 1e-7
        alpha = g2 / (2 * g2 + sum_act * g3 + eps)
        alpha = torch.where(G != 0.0, alpha, torch.zeros_like(alpha))
        weights = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)
    elif mode == "layercam":
        weights = F.relu(G)
    elif mode == "hirescam":
        weights = G
    else:                                             # xgradcam
        weights = (G * A).sum(dim=(2, 3), keepdim=True) / (A.sum(dim=(2, 3), keepdim=True) + 1e-7)

    cam = F.relu((weights * A).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
    return cam.squeeze(1)


@METHODS.register("grad_cam")
def get_gradcam(model_wrapper, **kwargs):
    def method(inputs, target):
        return _generic_gradcam(model_wrapper, inputs, target, plus_plus=False)
    return method


@METHODS.register("grad_cam_plus_plus")
def get_gradcam_plus_plus(model_wrapper, **kwargs):
    def method(inputs, target):
        return _generic_gradcam(model_wrapper, inputs, target, plus_plus=True)
    return method


def _register_cam(name, mode):
    @METHODS.register(name)
    def get(model_wrapper, **kwargs):
        def method(inputs, target):
            return _generic_gradcam(model_wrapper, inputs, target, mode=mode)
        return method
    return get


get_layercam = _register_cam("layercam", "layercam")
get_hirescam = _register_cam("hirescam", "hirescam")
get_xgradcam = _register_cam("xgradcam", "xgradcam")


@torch.no_grad()
def _score_cam(model_wrapper, inputs: torch.Tensor, target: int, batch: int = 64) -> torch.Tensor:
    """Score-CAM (Wang et al., CVPR-W 2020): gradient-free channel weights.

    Each channel of the last feature map, upsampled and min-max normalized to [0, 1],
    masks the input; its weight is the target's softmax score on the masked input,
    softmax-normalized over channels as in the original paper.
    """
    cam_format = getattr(model_wrapper, "cam_format", "nchw")
    with torch.enable_grad():                         # the ViT path hooks a block output
        feat, _ = _cam_features(model_wrapper, inputs.detach())
    A = _to_nchw(feat.detach(), cam_format)[0]        # [C, h, w]
    M = F.interpolate(A[:, None], size=inputs.shape[-2:], mode="bilinear", align_corners=False)
    lo = M.amin(dim=(2, 3), keepdim=True)
    hi = M.amax(dim=(2, 3), keepdim=True)
    M = (M - lo) / (hi - lo).clamp_min(1e-7)          # [C, 1, H, W]
    model = model_wrapper.model
    scores = [model(inputs * M[i:i + batch]).softmax(-1)[:, target] for i in range(0, M.shape[0], batch)]
    w = torch.cat(scores).softmax(0)                  # [C]
    cam = F.relu((w[:, None, None] * A).sum(0, keepdim=True))[None]
    cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
    return cam.squeeze(1)


@METHODS.register("score_cam")
def get_score_cam(model_wrapper, **kwargs):
    def method(inputs, target):
        return _score_cam(model_wrapper, inputs, target)
    return method
