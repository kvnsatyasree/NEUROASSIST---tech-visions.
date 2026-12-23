"""Shared model definition, preprocessing, inference and Grad-CAM."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NOTUMOR = CLASSES.index("notumor")
IMG = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
ART = Path(__file__).resolve().parent / "artifacts"

eval_tf = transforms.Compose([
    transforms.Grayscale(3), transforms.Resize((IMG, IMG)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

train_tf = transforms.Compose([
    transforms.Grayscale(3),
    transforms.RandomResizedCrop(IMG, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.2, 0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def build_model(pretrained=True):
    w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m


def build_model_b(pretrained=True):
    """Second, independent AI: EfficientNet-B0 (different architecture), trained on the same Training/ split."""
    w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.efficientnet_b0(weights=w)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASSES))
    return m


def load_model_b(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = build_model_b(pretrained=False)
    m.load_state_dict(torch.load(ART / "model_b.pt", map_location=device))
    return m.to(device).eval()


def load_model(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = build_model(pretrained=False)
    m.load_state_dict(torch.load(ART / "model.pt", map_location=device))
    return m.to(device).eval(), device


def probs_to_result(p, threshold):
    """p: class probabilities (4,). Abnormality score = 1 - P(notumor)."""
    p_abn = float(1 - p[NOTUMOR])
    tumor_idx = [i for i in range(len(CLASSES)) if i != NOTUMOR]
    top = max(tumor_idx, key=lambda i: p[i])
    return {
        "p_abnormal": p_abn,
        "flagged": p_abn >= threshold,
        "class_probs": {c: float(p[i]) for i, c in enumerate(CLASSES)},
        "most_likely_pattern": CLASSES[top],
        "pattern_prob_given_abnormal": float(p[top] / max(p_abn, 1e-8)),
    }


class GradCAM:
    """Multi-layer Grad-CAM (layer3 14x14 x layer4 7x7) with horizontal-flip averaging.
    Target = log-odds of 'abnormal' (logsumexp of tumor logits - notumor logit), which does not
    saturate like a probability does, so maps stay informative for very confident slices."""

    def __init__(self, model):
        self.model, self.store = model, {}
        for name in ("layer3", "layer4"):
            layer = getattr(model, name)
            layer.register_forward_hook(lambda m, i, o, n=name: self.store.__setitem__(n + "_a", o))
            layer.register_full_backward_hook(lambda m, gi, go, n=name: self.store.__setitem__(n + "_g", go[0]))

    def _one(self, x):
        self.model.zero_grad()
        logits = self.model(x)
        tumor = torch.cat([logits[:, :NOTUMOR], logits[:, NOTUMOR + 1:]], 1)
        target = torch.logsumexp(tumor, 1) - logits[:, NOTUMOR]
        target.sum().backward()
        cams = []
        for n in ("layer3", "layer4"):
            a, g = self.store[n + "_a"], self.store[n + "_g"]
            c = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
            c = F.interpolate(c, size=(IMG, IMG), mode="bilinear", align_corners=False)[0, 0]
            cams.append(c / (c.max() + 1e-8))
        cam = cams[1] * torch.sqrt(cams[0] + 1e-8)  # coarse layer4 location, sharpened by layer3 detail
        return cam, logits.softmax(1)[0]

    def __call__(self, x):
        cam, p = self._one(x)
        cam_f, _ = self._one(torch.flip(x.detach(), dims=[3]).requires_grad_(True))
        cam = (cam + torch.flip(cam_f, dims=[1])) / 2
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), p.detach().cpu().numpy()


@torch.no_grad()
def embed(model, x):
    """512-d image fingerprint from the main model (ResNet-18 features before the classifier), L2-normalised."""
    m = model
    h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    h = m.layer4(m.layer3(m.layer2(m.layer1(h))))
    f = torch.flatten(m.avgpool(h), 1)
    return F.normalize(f, dim=1)


def head_mask(img: Image.Image, size):
    from scipy import ndimage
    g = np.asarray(img.convert("L").resize(size), dtype=np.float32) / 255.0
    m = ndimage.binary_opening(g > 0.08, iterations=2)
    lab, n = ndimage.label(m)
    if n:
        m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    return ndimage.binary_fill_holes(m)


SKULL_BAND = 0.05


def localize(img: Image.Image, cam: np.ndarray, rel=0.5, max_regions=2, min_rel_strength=0.35):
    """Suspected regions = connected areas of the heat map (>= rel * max) inside the brain, strongest first.
    Returns a list of regions (mask + box in ORIGINAL pixels + relative strength). Approximate: not a segmentation."""
    from scipy import ndimage
    W, H = img.size
    c = np.asarray(Image.fromarray(np.float32(cam)).resize((W, H), Image.BILINEAR))
    head = head_mask(img, (W, H))
    # Ignore the outer band of the head (skull / scalp): the classifier sometimes attends there,
    # which is a shortcut, not a lesion. Band = 5% of image width.
    inner = ndimage.distance_transform_edt(head) > SKULL_BAND * W
    c = c * (inner if inner.sum() > 0.2 * head.sum() else head)
    if c.max() <= 0:
        return []
    lab, n = ndimage.label(c >= rel * c.max())
    if n == 0:
        return []
    sums = np.asarray(ndimage.sum(c, lab, index=range(1, n + 1)))
    order = np.argsort(-sums)
    regions = []
    for k in order[:max_regions]:
        strength = float(sums[k] / sums[order[0]])
        if regions and strength < min_rel_strength:
            break
        m = lab == (k + 1)
        ys, xs = np.nonzero(m)
        regions.append({"mask": m, "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                        "strength": round(strength, 3), "area_frac_of_head": float(m.sum() / max(head.sum(), 1)),
                        "centroid": [float(xs.mean() / W), float(ys.mean() / H)]})
    return regions


def draw_localization(img: Image.Image, regions):
    """Original scan with each suspected region outlined (red = strongest, orange = second), a labelled box,
    and a zoomed inset of the strongest region."""
    from PIL import ImageDraw, ImageFont
    from scipy import ndimage
    base = img.convert("RGB")
    W, H = base.size
    if not regions:
        return base
    out = np.asarray(base).astype(np.float32)
    colors = [(255, 40, 40), (255, 150, 0)]
    for reg, col in zip(regions, colors):
        m = reg["mask"]
        out[m] = out[m] * 0.65 + np.array(col) * 0.35
        edge = ndimage.binary_dilation(m & ~ndimage.binary_erosion(m, iterations=2), iterations=1)
        out[edge] = col
    im = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(12, W // 34))
    except OSError:
        font = ImageFont.load_default()
    pad = max(6, int(0.02 * W))
    for i, (reg, col) in enumerate(zip(regions, colors)):
        x0, y0, x1, y1 = reg["box"]
        bx = [max(0, x0 - pad), max(0, y0 - pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad)]
        d.rectangle(bx, outline=col, width=max(2, W // 200))
        label = "1: check here first" if i == 0 else f"2: also check ({reg['strength']:.0%})"
        th = max(14, W // 30)
        ty = bx[1] - th - 2 if bx[1] > th + 2 else bx[3] + 2
        tw = d.textlength(label, font=font)
        tx = min(max(0, bx[0]), W - tw - 6)
        d.rectangle([tx, ty, tx + tw + 6, ty + th], fill=(0, 0, 0))
        d.text((tx + 3, ty), label, fill=col, font=font)
    # zoomed inset of region 1 (corner farthest from it)
    x0, y0, x1, y1 = regions[0]["box"]
    side = max(x1 - x0, y1 - y0) + 4 * pad
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    crop = base.crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2)).resize((W // 3, H // 3))
    ix = 4 if cx > W / 2 else W - W // 3 - 4
    iy = 4 if cy > H / 2 else H - H // 3 - 4
    im.paste(crop, (ix, iy))
    d.rectangle([ix - 1, iy - 1, ix + W // 3, iy + H // 3], outline=colors[0], width=2)
    d.text((ix + 3, iy + 2), "zoom: region 1", fill=colors[0], font=font)
    return im


def describe_heatmap(img: Image.Image, cam: np.ndarray, hot=0.6):
    """Turn the Grad-CAM map into text facts a text-only LLM can use (no vision model needed).
    Sides are IMAGE left/right (radiological convention may flip patient side)."""
    g = np.asarray(img.convert("L").resize((IMG, IMG)), dtype=np.float32) / 255.0
    head = g > 0.08                                   # crude head mask: non-background pixels
    c = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((IMG, IMG), Image.BILINEAR)) / 255.0
    m = c >= hot
    if m.sum() == 0:
        return {"hotspot": "none", "text": "No strong focus in the heat map."}
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean() / IMG, ys.mean() / IMG
    horiz = "image-left" if cx < 0.42 else "image-right" if cx > 0.58 else "midline/central"
    vert = "upper" if cy < 0.38 else "lower" if cy > 0.62 else "middle"
    area = float(m.sum() / max(head.sum(), 1))
    inside = float((m & head).sum() / m.sum())
    size = "small, focal" if area < 0.08 else "moderate" if area < 0.25 else "large, diffuse"
    warn = "" if inside > 0.7 else " WARNING: much of the focus lies outside the head (background/edge), so the heat map may be unreliable."
    text = (f"Heat-map focus is {size} (~{area:.0%} of head area), centred in the {vert} {horiz} part of the image; "
            f"{inside:.0%} of the focus lies inside the head.{warn}")
    return {"hotspot": f"{vert} {horiz}", "size": size, "area_frac": round(area, 3),
            "inside_head_frac": round(inside, 3), "text": text}


def overlay(img: Image.Image, cam: np.ndarray, alpha=0.4):
    import matplotlib.cm as cm
    base = img.convert("RGB").resize((IMG * 2, IMG * 2))
    heat = Image.fromarray(np.uint8(cam * 255)).resize(base.size, Image.BILINEAR)
    colored = Image.fromarray(np.uint8(cm.jet(np.asarray(heat) / 255.0)[..., :3] * 255))
    return Image.blend(base, colored, alpha)
