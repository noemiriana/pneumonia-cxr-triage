"""Interpretability: Class Activation Maps (CAM) for a ResNet."""
import matplotlib.patches as patches
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def compute_cam(model, img):
    """CAM = weighted sum of the last convolutional feature maps, with the weights of the final layer.
    img: normalized tensor (1, H, W). Returns (cam of shape H x W, probability)."""
    device = next(model.parameters()).device
    model.eval()
    feature_extractor = nn.Sequential(*list(model.children())[:-2])     # everything except avgpool and fc
    feature_maps = feature_extractor(img.unsqueeze(0).to(device))[0]    # (512, h, w)
    prob = torch.sigmoid(model.fc(feature_maps.mean(dim=(1, 2)))).item()
    cam = (model.fc.weight[0].view(-1, 1, 1) * feature_maps).sum(dim=0)  # (h, w)
    cam = F.interpolate(cam[None, None], size=img.shape[1:], mode="bilinear")[0, 0]  # upscale to H x W
    return cam.cpu().numpy(), prob


def draw_boxes(ax, patient_id, boxes, scale=1.0, offset=0, color="red"):
    """Draw the ground-truth bounding boxes of a patient.
    scale / offset convert from 1024 coordinates to resized (and possibly cropped) coordinates."""
    for _, b in boxes[boxes["patientId"] == patient_id].iterrows():
        ax.add_patch(patches.Rectangle((b["x"] * scale - offset, b["y"] * scale - offset),
                                       b["width"] * scale, b["height"] * scale,
                                       edgecolor=color, fill=False, linewidth=2))


def plot_cam(ax, model, dataset, X, idx, patient_id, boxes, cfg, crop=None, title=""):
    """Overlay the CAM on the image (colors are scaled per image) with ground-truth boxes in green."""
    cam, prob = compute_cam(model, dataset[idx][0])
    img, offset = X[idx], 0
    if crop is not None:                                   # the model saw only the central crop
        offset = (cfg["images"]["img_size"] - crop) // 2
        img = img[offset:offset + crop, offset:offset + crop]
    ax.imshow(img, cmap="gray")
    ax.imshow(cam, cmap="jet", alpha=0.4)
    draw_boxes(ax, patient_id, boxes, scale=cfg["images"]["box_scale"], offset=offset, color="lime")
    ax.set_title(f"{title} p={prob:.2f}", fontsize=9)
    ax.axis("off")
