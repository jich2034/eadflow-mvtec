import glob
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms
from sklearn.metrics import f1_score, roc_auc_score

from src.model import build_input_normalize, get_pretrained_vgg

PATCH_SIZE = 256
TRIM = 32
STRIDE = PATCH_SIZE - 2 * TRIM  # 192
MAX_SAMPLES_PER_IMAGE = 2048
COV_REG = 1e-3


import time
import pynvml


class ThermalGuard:
    def __init__(self, target_temp: int = 75):
        self.target_temp = target_temp
        self.gpu_handle = None
        self.has_nvml = False
        self.setup()

    def setup(self) -> None:
        """学習開始時にNVIDIA GPU (GTX 1050 Ti) を自動検出"""
        try:
            pynvml.nvmlInit()
            for i in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")
                if "1050" in name or "NVIDIA" in name.upper():
                    self.gpu_handle = handle
                    self.has_nvml = True
#                    print(
#                        f"温度監視GPUを特定しました: [{i}] {name} "
#                        f"(目標上限: {self.target_temp}℃)"
#                    )
                    break
        except Exception as e:
            print(f"GPU Temperature Monitoring Initialization Failed (Operating with a Fixed Interval): {e}")

    def wait(self) -> None:
        """呼び出されたタイミングで温度を見て4段階ブレーキをかける"""
        if not self.has_nvml:
            time.sleep(0.8)
            return

        try:
            temp = pynvml.nvmlDeviceGetTemperature(
                self.gpu_handle, pynvml.NVML_TEMPERATURE_GPU
            )
        except Exception:
            time.sleep(0.8)
            return

        # 75℃制限用の4段階ブレーキ
        if temp < self.target_temp - 4:       # 71℃未満：全力稼働
            sleep_sec = 0.05
        elif temp < self.target_temp:         # 71〜74℃：早めに軽く息継ぎして75℃到達を防ぐ
            sleep_sec = 0.6
        elif temp < self.target_temp + 3:     # 75〜77℃：しっかり休憩して75℃未満へ戻す
            sleep_sec = 1.8
        else:                                 # 78℃以上：緊急冷却モードで長めに休む
            sleep_sec = 3.5

        time.sleep(sleep_sec)


def apply_roi_mask(score_map: np.ndarray, img_rgb: np.ndarray, erode_px: int = 50) -> np.ndarray:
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


def get_region_based_score(
    score_map: np.ndarray,
    pixel_th: float,
    min_area: int = 120,
    min_energy: float = 200.0,
) -> float:
    binary_mask = (score_map > pixel_th).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    total_energy = 0.0
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        region_scores = score_map[labels == i]
        energy = float(np.sum(np.maximum(region_scores - pixel_th, 0.0)))
        if energy < min_energy:
            continue
        total_energy += energy
    return total_energy


def save_boxed_visualization(
    img_path: str,
    score_map: np.ndarray,
    pixel_th: float,
    img_th: float,
    out_path: str,
    min_area: int = 120,
    min_energy: float = 200.0,
) -> None:
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")

    binary_mask = (score_map > pixel_th).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    total_energy = 0.0
    box_count = 0

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        region_scores = score_map[labels == i]
        energy = float(np.sum(np.maximum(region_scores - pixel_th, 0.0)))
        if energy < min_energy:
            continue

        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        total_energy += energy
        box_count += 1

        cv2.rectangle(img_bgr, (x, y), (x + w, y + h), (0, 0, 255), 4)
        cv2.putText(
            img_bgr,
            f"E={energy:.0f}",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    verdict = "NG" if total_energy > img_th else "OK"
    header = (
        f"openimages-300 Stage2 Maha+7x7 | {verdict} | "
        f"score={total_energy:.1f} (th={img_th:.1f}) | boxes={box_count}"
    )
    cv2.putText(
        img_bgr,
        header,
        (24, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 0, 255) if verdict == "NG" else (0, 180, 0),
        3,
        cv2.LINE_AA,
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, img_bgr)
    print(f"Saved boxed image: {out_path} ({verdict}, boxes={box_count})")


@torch.no_grad()
def extract_stage_feature_local_avg(
    backbone: torch.nn.Module,
    x: torch.Tensor,
    stage_idx: int,
) -> torch.Tensor:
    pools: list[torch.Tensor] = []
    handles = [
        m.register_forward_hook(lambda _mod, _inp, out: pools.append(out))
        for m in backbone.modules()
        if isinstance(m, torch.nn.MaxPool2d)
    ]
    try:
        backbone(x)
    finally:
        for h in handles:
            h.remove()

    # L2 正規化は行わず、3x3 近傍平均だけを追加して共分散ホワイトニングへ渡す
    #return F.avg_pool2d(pools[stage_idx - 1], kernel_size=3, stride=1, padding=1)
    #return F.avg_pool2d(pools[stage_idx - 1], kernel_size=5, stride=1, padding=2)
    return F.avg_pool2d(pools[stage_idx - 1], kernel_size=7, stride=1, padding=3)

@torch.no_grad()
def fit_channel_gaussian(
    backbone: torch.nn.Module,
    image_paths: list[str],
    transform: transforms.Compose,
    device: torch.device,
    stage_idx: int,
    thermal_guard: ThermalGuard | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(42)
    sum_vec = None
    sum_outer = None
    total_count = 0

    for path in image_paths:
        img_rgb = np.array(Image.open(path).convert("RGB"))
        h, w, _ = img_rgb.shape
        x_pad = F.pad(transform(img_rgb).unsqueeze(0), (TRIM, TRIM, TRIM, TRIM), mode="reflect")

        for y in range(0, h, STRIDE):
            for x in range(0, w, STRIDE):
                patch = x_pad[:, :, y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                ph, pw = patch.shape[-2], patch.shape[-1]
                if ph < PATCH_SIZE or pw < PATCH_SIZE:
                    patch = F.pad(patch, (0, PATCH_SIZE - pw, 0, PATCH_SIZE - ph), mode="reflect")

                feat = extract_stage_feature_local_avg(backbone, patch.to(device), stage_idx)
                vecs = feat[0].permute(1, 2, 0).reshape(-1, feat.shape[1]).double().cpu()
                if vecs.shape[0] > 64:
                    vecs = vecs[rng.choice(vecs.shape[0], size=64, replace=False)]

                if sum_vec is None:
                    c = vecs.shape[1]
                    sum_vec = torch.zeros(c, dtype=torch.float64)
                    sum_outer = torch.zeros((c, c), dtype=torch.float64)

                sum_vec += vecs.sum(dim=0)
                sum_outer += vecs.T @ vecs
                total_count += vecs.shape[0]
                if total_count >= MAX_SAMPLES_PER_IMAGE * len(image_paths):
                    break
        if thermal_guard is not None:
            thermal_guard.wait()

    mean = sum_vec / total_count
    cov = (sum_outer / total_count) - torch.outer(mean, mean)
    inv_cov = torch.linalg.inv(cov + COV_REG * torch.eye(cov.shape[0], dtype=torch.float64))
    return mean.float().to(device), inv_cov.float().to(device)


@torch.no_grad()
def predict_mahalanobis_map(
    backbone: torch.nn.Module,
    img_rgb: np.ndarray,
    transform: transforms.Compose,
    mean: torch.Tensor,
    inv_cov: torch.Tensor,
    device: torch.device,
    stage_idx: int,
    thermal_guard: ThermalGuard | None = None,
) -> np.ndarray:
    h, w, _ = img_rgb.shape
    x_pad = F.pad(transform(img_rgb).unsqueeze(0), (TRIM, TRIM, TRIM, TRIM), mode="reflect")
    score_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)

    for y in range(0, h, STRIDE):
        for x in range(0, w, STRIDE):
            patch = x_pad[:, :, y : y + PATCH_SIZE, x : x + PATCH_SIZE]
            ph, pw = patch.shape[-2], patch.shape[-1]
            if ph < PATCH_SIZE or pw < PATCH_SIZE:
                patch = F.pad(patch, (0, PATCH_SIZE - pw, 0, PATCH_SIZE - ph), mode="reflect")

            feat = extract_stage_feature_local_avg(backbone, patch.to(device), stage_idx)
            diff = feat[0].permute(1, 2, 0) - mean
            dist_sq = torch.einsum("hwc,cd,hwd->hw", diff, inv_cov, diff).clamp_min(0.0)
            dist_up = F.interpolate(
                torch.sqrt(dist_sq).unsqueeze(0).unsqueeze(0),
                size=(PATCH_SIZE, PATCH_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            center = dist_up[0, 0, TRIM : PATCH_SIZE - TRIM, TRIM : PATCH_SIZE - TRIM].cpu().numpy()

            y_end, x_end = min(y + STRIDE, h), min(x + STRIDE, w)
            score_sum[y:y_end, x:x_end] += center[: y_end - y, : x_end - x]
            weight_sum[y:y_end, x:x_end] += 1.0
            
        if thermal_guard is not None:
            thermal_guard.wait()

    return score_sum / np.maximum(weight_sum, 1.0)


def build_mask_index(test_public_dir: str) -> dict[str, str]:
    index: dict[str, str] = {}
    for p in glob.glob(os.path.join(test_public_dir, "**", "*.png"), recursive=True):
        norm = p.replace("\\", "/")
        low = norm.lower()
        if "ground_truth" not in low and not low.endswith("_mask.png"):
            continue
        stem = os.path.splitext(os.path.basename(norm))[0].lower()
        index[stem] = p
        if stem.endswith("_mask"):
            index[stem[:-5]] = p
    return index


def load_gt_mask(
    img_path: str,
    shape_hw: tuple[int, int],
    mask_index: dict[str, str],
) -> tuple[np.ndarray, bool]:
    norm = img_path.replace("\\", "/").lower()
    stem = os.path.splitext(os.path.basename(norm))[0]
    if "/good/" in norm or ("good" in stem and "bad" not in norm):
        return np.zeros(shape_hw, dtype=np.uint8), False

    mask_path = mask_index.get(f"{stem}_mask") or mask_index.get(stem)
    if mask_path is None:
        return np.zeros(shape_hw, dtype=np.uint8), False

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros(shape_hw, dtype=np.uint8), False
    return (mask > 127).astype(np.uint8), True


    target_key = os.getenv("BOX_TARGET", "bad_003_regular").lower()
    out_path = os.getenv(
        "BOX_OUT",
        "results/sheet_metal_oi300_maha7x7_boxed.png",
    )
    hit = next(
        (
            (p, m)
            for p, m in zip(test_paths, maps)
            if target_key in os.path.basename(p).lower()
        ),
        None,
    )
    if hit is None:
        raise FileNotFoundError(f"Target image matching '{target_key}' not found.")
    save_boxed_visualization(hit[0], hit[1], pixel_th, img_th, out_path)


def save_boxed_visualization(
    img_path: str,
    score_map: np.ndarray,
    pixel_th: float,
    img_th: float,
    out_path: str,
    min_area: int = 40,
) -> None:
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")

    binary_mask = (score_map > pixel_th).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    total_energy = 0.0
    box_count = 0

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        region_scores = score_map[labels == i]
        energy = float(np.sum(np.maximum(region_scores - pixel_th, 0.0)))
        total_energy += energy
        box_count += 1

        cv2.rectangle(img_bgr, (x, y), (x + w, y + h), (0, 0, 255), 4)
        cv2.putText(
            img_bgr,
            f"E={energy:.0f}",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    verdict = "NG" if total_energy > img_th else "OK"
    header = (
        f"openimages-300 Stage2 Maha+7x7 | {verdict} | "
        f"score={total_energy:.1f} (th={img_th:.1f}) | boxes={box_count}"
    )
    cv2.putText(
        img_bgr,
        header,
        (24, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 0, 255) if verdict == "NG" else (0, 180, 0),
        3,
        cv2.LINE_AA,
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, img_bgr)
    print(f"Saved boxed image: {out_path} ({verdict}, boxes={box_count})")


def main() -> None:
    profile = os.getenv("EADFLOW_BACKBONE", "openimages-300")
    stage_idx = int(os.getenv("EADFLOW_STAGE", "2"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thermal_guard = ThermalGuard(target_temp=75)

    transform = transforms.Compose([transforms.ToTensor(), build_input_normalize(profile)])
    backbone = get_pretrained_vgg(profile_name=profile, device=device)

    data_roots = [
        "./data/mvtec_ad_2/sheet_metal",
        "C:/dataset/mvtec_ad_2/sheet_metal",
    ]
    data_root = next((r for r in data_roots if os.path.isdir(r)), None)
    if data_root is None:
        raise FileNotFoundError(f"sheet_metal folder not found in: {data_roots}")

    train_paths = sorted(glob.glob(os.path.join(data_root, "train", "good", "*.png")))
    test_paths = sorted([
        p for p in glob.glob(os.path.join(data_root, "test_public", "**", "*.png"), recursive=True)
        if not p.endswith("_mask.png") and "ground_truth" not in p.replace("\\", "/")
    ])

    mean, inv_cov = fit_channel_gaussian(
        backbone, train_paths, transform, device, stage_idx, thermal_guard
    )

    maps, labels, is_reg_list, good_reg_pixels = [], [], [], []
    for p in test_paths:
        img_rgb = np.array(Image.open(p).convert("RGB"))
        smap = apply_roi_mask(
            predict_mahalanobis_map(backbone, img_rgb, transform, mean, inv_cov, device, stage_idx, thermal_guard=thermal_guard,),
            img_rgb,
        )
        norm_p = p.replace("\\", "/").lower()
        fname = os.path.basename(norm_p)
        is_good = ("/good/" in norm_p) or ("good" in fname and "bad" not in norm_p)
        is_reg = "regular" in fname

        maps.append(smap)
        labels.append(0 if is_good else 1)
        is_reg_list.append(is_reg)
        if is_good and is_reg:
            good_reg_pixels.append(smap[smap > 0].ravel())
        thermal_guard.wait()

    pixel_th = float(np.percentile(np.concatenate(good_reg_pixels), 99.85))
    scores = np.array([get_region_based_score(m, pixel_th) for m in maps])
    labels_arr = np.array(labels)
    reg_mask = np.array(is_reg_list)

    # 正常(regular)の最大スコアを画像判定閾値として F1 を算出
    good_reg_mask = reg_mask & (labels_arr == 0)
    img_th = float(np.max(scores[good_reg_mask]))
    preds_all = (scores > img_th).astype(int)
    f1_reg = f1_score(labels_arr[reg_mask], preds_all[reg_mask])
    f1_all = f1_score(labels_arr, preds_all)

    # 省メモリのため 1/4 解像度に揃えて Pixel-level AUROC を算出
    test_public_dir = os.path.join(data_root, "test_public")
    mask_index = build_mask_index(test_public_dir)

    pix_y, pix_s = [], []
    matched_masks = 0
    for p, m in zip(test_paths, maps):
        gt, matched = load_gt_mask(p, m.shape, mask_index)
        if matched:
            matched_masks += 1
        sh, sw = max(1, m.shape[0] // 4), max(1, m.shape[1] // 4)
        pix_y.append(cv2.resize(gt, (sw, sh), interpolation=cv2.INTER_NEAREST).ravel())
        pix_s.append(cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA).ravel())

    pix_y_arr = np.concatenate(pix_y)
    pix_s_arr = np.concatenate(pix_s)
    if np.unique(pix_y_arr).size >= 2:
        pix_auroc_str = f"{roc_auc_score(pix_y_arr, pix_s_arr):.4f}"
    else:
        pix_auroc_str = f"N/A (matched_masks={matched_masks}, index={len(mask_index)})"

    print(
        f"[{profile} | Stage {stage_idx} | Mahalanobis + 7x7 AvgPool] "
        f"pixel_th={pixel_th:.2f} | img_th={img_th:.2f} | "
        f"Image AUROC (reg/all): {roc_auc_score(labels_arr[reg_mask], scores[reg_mask]):.4f} / "
        f"{roc_auc_score(labels_arr, scores):.4f} | "
        f"F1 (reg/all): {f1_reg:.4f} / {f1_all:.4f} | "
        f"Pixel AUROC (all): {pix_auroc_str} (masks={matched_masks})"
    )

    target_key = os.getenv("BOX_TARGET", "bad/003_regular").replace("\\", "/").lower()
    out_path = os.getenv(
        "BOX_OUT",
        "results/sheet_metal_oi300_maha7x7_boxed.png",
    )
    hit = next(
        (
            (p, m)
            for p, m in zip(test_paths, maps)
            if target_key in p.replace("\\", "/").lower()
        ),
        None,
    )
    if hit is None:
        sample_bad = [p for p in test_paths if "/bad/" in p.replace("\\", "/").lower()][:5]
        raise FileNotFoundError(
            f"Target image matching '{target_key}' not found. Examples: {sample_bad}"
        )
    save_boxed_visualization(hit[0], hit[1], pixel_th, img_th, out_path)


    #print(
    #    f"[{profile} | Stage {stage_idx} | Mahalanobis + 3x3 AvgPool] "
    #    f"pixel_th={pixel_th:.2f} | 全条件 AUROC: {roc_auc_score(labels_arr, scores):.4f} | "
    #    f"標準(regular) AUROC: {roc_auc_score(labels_arr[reg_mask], scores[reg_mask]):.4f}"
    #)
    #print(
    #    f"[{profile} | Stage {stage_idx} | Mahalanobis + 5x5 AvgPool] "
    #    f"pixel_th={pixel_th:.2f} | 全条件 AUROC: {roc_auc_score(labels_arr, scores):.4f} | "
    #    f"標準(regular) AUROC: {roc_auc_score(labels_arr[reg_mask], scores[reg_mask]):.4f}"
    #)
    #print(
    #    f"[{profile} | Stage {stage_idx} | Mahalanobis + 7x7 AvgPool] "
    #    f"pixel_th={pixel_th:.2f} | 全条件 AUROC: {roc_auc_score(labels_arr, scores):.4f} | "
    #    f"標準(regular) AUROC: {roc_auc_score(labels_arr[reg_mask], scores[reg_mask]):.4f}"
    #)


if __name__ == "__main__":
    main()
