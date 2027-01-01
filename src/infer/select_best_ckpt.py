import os
import glob
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.model import EADFlowModule, get_pretrained_vgg
from src.infer.predict import predict_full_image_trimmed

import cv2
import numpy as np


def apply_roi_mask(score_map, img_rgb, erode_px=50):
    h, w, _ = img_rgb.shape
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (51, 51), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x_left = int(stats[largest_label, cv2.CC_STAT_LEFT])
        x_right = x_left + int(stats[largest_label, cv2.CC_STAT_WIDTH])
    else:
        x_left, x_right = 450, w - 350

    roi_mask = np.zeros((h, w), dtype=np.float32)
    x1 = min(w - 1, max(0, x_left + erode_px))
    x2 = max(x1 + 1, min(w, x_right - erode_px))
    roi_mask[:, x1:x2] = 1.0
    return score_map * roi_mask


def get_region_based_score(score_map, pixel_th, min_area=40):
    binary_mask = (score_map > pixel_th).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    total_anomaly_energy = 0.0

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        region_scores = score_map[labels == i]
        excess = np.maximum(region_scores - pixel_th, 0.0)
        total_anomaly_energy += float(np.sum(excess))

    return total_anomaly_energy

def evaluate_checkpoint(ckpt_path, test_images, device):
    vgg16 = get_pretrained_vgg()
    model = EADFlowModule.load_from_checkpoint(ckpt_path, trained_vgg=vgg16, strict=False, weights_only=True)
    model.to(device)
    model.eval()

    good_reg_images = [p for p in test_images if "good" in p.lower() and "_regular" in p.lower()]
    
    # 1. 基準となる正常画像(regular)から pixel_th を算出
    good_pixels = []
    for img_path in good_reg_images:
        s_map, img_rgb = predict_full_image_trimmed(model, img_path, device, patch_size=256, trim=32, batch_size=16)
        s_map = apply_roi_mask(s_map, img_rgb)
        valid = s_map[s_map > 0]
        if len(valid) > 0:
            good_pixels.append(valid[::4])
    pixel_th = float(np.percentile(np.concatenate(good_pixels), 99.85))

    # 2. 全テスト画像で領域エネルギーを算出し、AUROCを計算
    y_true_all, y_scores_all = [], []
    y_true_reg, y_scores_reg = [], []

    for img_path in test_images:
        name = os.path.basename(img_path).lower()
        cat = os.path.basename(os.path.dirname(img_path)).lower()
        is_anom = 1 if ("bad" in name or "bad" in cat) else 0

        s_map, img_rgb = predict_full_image_trimmed(model, img_path, device, patch_size=256, trim=32, batch_size=16)
        s_map = apply_roi_mask(s_map, img_rgb)
        score = get_region_based_score(s_map, pixel_th)

        y_true_all.append(is_anom)
        y_scores_all.append(score)
        if "_regular" in name:
            y_true_reg.append(is_anom)
            y_scores_reg.append(score)

    auroc_all = roc_auc_score(y_true_all, y_scores_all)
    auroc_reg = roc_auc_score(y_true_reg, y_scores_reg)
    return auroc_all, auroc_reg, pixel_th

def main():
    CKPT_DIR = "./checkpoints/sheet_metal_stage2_oi300_c05"
    TEST_DIR = "C:/Dataset/mvtec_ad_2/sheet_metal/test_public"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpts = sorted(glob.glob(os.path.join(CKPT_DIR, "stage2-epoch-*.ckpt")))
    test_images = sorted([
        p for p in glob.glob(os.path.join(TEST_DIR, "**", "*.png"), recursive=True)
        if not p.endswith("_mask.png")
    ])

    print(f"比較対象チェックポイント: {len(ckpts)} 個")
    for ckpt in ckpts:
        auroc_all, auroc_reg, pixel_th = evaluate_checkpoint(ckpt, test_images, device)
        print(f"[{os.path.basename(ckpt)}] pixel_th={pixel_th:.2f} | 全条件 AUROC: {auroc_all:.4f} | 標準(regular) AUROC: {auroc_reg:.4f}")

if __name__ == "__main__":
    main()
