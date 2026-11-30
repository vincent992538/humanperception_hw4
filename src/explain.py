"""ImageNet-supervised ViT-B/16 classifier with Grad-CAM and Attention Rollout explanations."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from transformers import ViTForImageClassification

MODEL_NAME = "google/vit-base-patch16-224"
INPUT_SIZE = 224
GRID = INPUT_SIZE // 16

# Whole image squashed to 224x224 (no center crop) so the token grid covers the
# same field of view as the human fixation map.
PREPROCESS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class VitExplainer:
    def __init__(self, device="cuda"):
        self.device = device
        self.model = ViTForImageClassification.from_pretrained(
            MODEL_NAME, attn_implementation="eager", use_safetensors=True
        ).to(device).eval()
        self.class_names = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.n_layers = len(self.model.vit.encoder.layer)

    def explain(self, image, target=None, head_fusion="mean", discard_ratio=0.0, cam_layers=(-1,)):
        """Returns probabilities, predicted index, and 14x14 Grad-CAM / rollout maps.

        Grad-CAM is taken at each block's `layernorm_before` output (the input of that
        block's attention); after the last block's attention, patch gradients are zero.
        `gradcam` is the map for cam_layers[-1]; `gradcam_by_layer` maps 1-based layer
        number -> map for every requested layer.
        """
        x = PREPROCESS(image).unsqueeze(0).to(self.device)
        layer_ids = [i % self.n_layers for i in cam_layers]
        acts = {}

        def make_hook(i):
            def fwd_hook(_m, _i, out):
                out.retain_grad()
                acts[i] = out
            return fwd_hook

        hooks = [self.model.vit.encoder.layer[i].layernorm_before.register_forward_hook(make_hook(i))
                 for i in layer_ids]
        try:
            out = self.model(pixel_values=x, output_attentions=True)
        finally:
            for h in hooks:
                h.remove()

        logits = out.logits
        probs = logits.softmax(-1)[0].detach().cpu().numpy()
        pred = int(probs.argmax())
        tgt = pred if target is None else target

        self.model.zero_grad(set_to_none=True)
        logits[0, tgt].backward()
        by_layer = {}
        for i in layer_ids:
            a = acts[i][0, 1:].detach()         # (196, C) patch tokens
            g = acts[i].grad[0, 1:].detach()
            weights = g.mean(dim=0)              # channel weights averaged over tokens
            by_layer[i + 1] = F.relu(a @ weights).reshape(GRID, GRID).cpu().numpy()

        attns = [t.detach() for t in out.attentions]
        prefixes = attention_rollout(attns, head_fusion, discard_ratio, return_prefixes=True)
        # Raw CLS->patch attention of each single layer, heads averaged (no rollout).
        raw = {l: a[0].mean(0)[0, 1:].reshape(GRID, GRID).cpu().numpy() for l, a in enumerate(attns, start=1)}
        return {"probs": probs, "pred": pred, "target": tgt,
                "rollout": prefixes[self.n_layers], "rollout_by_layer": prefixes,
                "raw_attn_by_layer": raw,
                "gradcam": by_layer[layer_ids[-1] + 1], "gradcam_by_layer": by_layer}


def attention_rollout(attentions, head_fusion="mean", discard_ratio=0.0, return_prefixes=False):
    """Abnar & Zuidema (2020) rollout; returns the CLS->patch row as a 14x14 map.

    With return_prefixes=True, returns {L: map} for the rollout of layers 1..L, L = 1..n_layers.
    """
    n = attentions[0].shape[-1]
    result = torch.eye(n, device=attentions[0].device)
    prefixes = {}
    for layer_no, attn in enumerate(attentions, start=1):
        a = attn[0]
        if head_fusion == "mean":
            a = a.mean(0)
        elif head_fusion == "max":
            a = a.max(0).values
        elif head_fusion == "min":
            a = a.min(0).values
        else:
            raise ValueError(head_fusion)
        if discard_ratio > 0:
            flat = a.flatten()
            k = int(flat.numel() * discard_ratio)
            idx = flat.topk(k, largest=False).indices
            idx = idx[idx != 0]  # never drop CLS->CLS
            flat[idx] = 0
            a = flat.view(n, n)
        a = 0.5 * a + 0.5 * torch.eye(n, device=a.device)  # account for residual connections
        a = a / a.sum(-1, keepdim=True)
        result = a @ result
        if return_prefixes:
            prefixes[layer_no] = result[0, 1:].reshape(GRID, GRID).cpu().numpy()
    if return_prefixes:
        return prefixes
    return result[0, 1:].reshape(GRID, GRID).cpu().numpy()


def to_image_space(grid_map, shape, sigma=0.0):
    """Upsample a token-grid map to image resolution (H, W), optionally blur, rescale to [0, 1]."""
    import cv2

    h, w = shape
    m = cv2.resize(grid_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    if sigma > 0:
        m = cv2.GaussianBlur(m, (0, 0), sigma)
    m = m - m.min()
    return m / m.max() if m.max() > 0 else m
