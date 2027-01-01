import glob
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

from src.model import build_input_normalize, get_pretrained_vgg

import time
import pynvml

PATCH_SIZE = 256
TRIM = 32
STRIDE = PATCH_SIZE - 2 * TRIM  # 192
CANDIDATES_PER_IMAGE = 256
BANK_SIZE = 4096
KNN_K = 3
COV_BATCH = 4096

class ThermalGuard:
    def __init__(self, target_temp: int = 75, accumulate_grad_batches: int = 1):
        self.target_temp = target_temp
        self.accumulate_grad_batches = accumulate_grad_batches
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
                    print(
                        f"温度監視GPUを特定しました: [{i}] {name} "
                        f"(目標上限: {self.target_temp}℃)"
                    )
                    break
        except Exception as e:
            print(f"GPU温度監視の初期化失敗（固定休憩で動作）: {e}")

    def step(self, batch_idx: int, accumulate_grad_batches: int | None = None) -> None:
        """勾配累積による実際の重み更新が終わった直後に温度をチェック"""
        accum = (
            self.accumulate_grad_batches
            if accumulate_grad_batches is None
            else accumulate_grad_batches
        )
        if (batch_idx + 1) % accum != 0:
            return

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

def get_region_based_score(score_map: np.ndarray, pixel_th: float, min_area: int = 40) -> float:
    binary_mask = (score_map > pixel_th).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    total_energy = 0.0
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        region_scores = score_map[labels == i]
        total_energy += float(np.sum(np.maximum(region_scores - pixel_th, 0.0)))
    return total_energy

@torch.no_grad()
def extract_stage_l2(backbone: torch.nn.Module, x: torch.Tensor, stage_idx: int) -> torch.Tensor:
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

    # 近傍 3x3 の局所平均で PatchCore 相当のローカル文脈を含めてから L2 正規化
    feat = F.avg_pool2d(pools[stage_idx - 1], kernel_size=3, stride=1, padding=1)
    return F.normalize(feat, p=2, dim=1)

@torch.no_grad()
def greedy_coreset_cosine(candidates: torch.Tensor, bank_size: int, device: torch.device) -> torch.Tensor:
    n = candidates.shape[0]
    if n <= bank_size:
        return candidates.to(device)

    feats = candidates.to(device)
    selected = [0]
    # 1 - cos_sim を距離として最小距離を更新
    min_dist = 1.0 - (feats @ feats[0])
    for _ in range(1, bank_size):
        next_idx = int(torch.argmax(min_dist).item())
        selected.append(next_idx)
        dist_new = 1.0 - (feats @ feats[next_idx])
        min_dist = torch.minimum(min_dist, dist_new)
    return feats[selected].contiguous()

@torch.no_grad()
def build_memory_bank(
    backbone: torch.nn.Module,
    image_paths: list[str],
    transform: transforms.Compose,
    device: torch.device,
    stage_idx: int,
    wait_if_hot,
) -> torch.Tensor:
    rng = np.random.default_rng(42)
    collected: list[torch.Tensor] = []

    for path in image_paths:
        img_rgb = np.array(Image.open(path).convert("RGB"))
        h, w, _ = img_rgb.shape
        x_pad = F.pad(transform(img_rgb).unsqueeze(0), (TRIM, TRIM, TRIM, TRIM), mode="reflect")

        img_vecs: list[torch.Tensor] = []
        for y in range(0, h, STRIDE):
            for x in range(0, w, STRIDE):
                patch = x_pad[:, :, y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                ph, pw = patch.shape[-2], patch.shape[-1]
                if ph < PATCH_SIZE or pw < PATCH_SIZE:
                    patch = F.pad(patch, (0, PATCH_SIZE - pw, 0, PATCH_SIZE - ph), mode="reflect")
                feat = extract_stage_l2(backbone, patch.to(device), stage_idx)
                img_vecs.append(feat[0].permute(1, 2, 0).reshape(-1, feat.shape[1]).cpu())

        all_vecs = torch.cat(img_vecs, dim=0)
        if all_vecs.shape[0] > CANDIDATES_PER_IMAGE:
            idx = rng.choice(all_vecs.shape[0], size=CANDIDATES_PER_IMAGE, replace=False)
            all_vecs = all_vecs[idx]
        collected.append(all_vecs)
        wait_if_hot()

    candidates = torch.cat(collected, dim=0)
    return greedy_coreset_cosine(candidates, BANK_SIZE, device)

@torch.no_grad()
def predict_knn_map(
    backbone: torch.nn.Module,
    img_rgb: np.ndarray,
    transform: transforms.Compose,
    bank: torch.Tensor,
    device: torch.device,
    stage_idx: int,
) -> np.ndarray:
    h, w, _ = img_rgb.shape
    x_pad = F.pad(transform(img_rgb).unsqueeze(0), (TRIM, TRIM, TRIM, TRIM), mode="reflect")
    score_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    bank_t = bank.T  # [C, BANK_SIZE]

    for y in range(0, h, STRIDE):
        for x in range(0, w, STRIDE):
            patch = x_pad[:, :, y : y + PATCH_SIZE, x : x + PATCH_SIZE]
            ph, pw = patch.shape[-2], patch.shape[-1]
            if ph < PATCH_SIZE or pw < PATCH_SIZE:
                patch = F.pad(patch, (0, PATCH_SIZE - pw, 0, PATCH_SIZE - ph), mode="reflect")

            feat = extract_stage_l2(backbone, patch.to(device), stage_idx)  # [1, C, Hf, Wf]
            _, _, hf, wf = feat.shape
            q = feat[0].permute(1, 2, 0).reshape(-1, feat.shape[1])  # [Hf*Wf, C]

            dists = []
            for start in range(0, q.shape[0], COV_BATCH):
                sim = q[start : start + COV_BATCH] @ bank_t
                top_sim = torch.topk(sim, k=KNN_K, dim=1).values
                dists.append(1.0 - top_sim.mean(dim=1))

            dist_map = torch.cat(dists, dim=0).reshape(1, 1, hf, wf)
            dist_up = F.interpolate(dist_map, size=(PATCH_SIZE, PATCH_SIZE), mode="bilinear", align_corners=False)
            center = dist_up[0, 0, TRIM : PATCH_SIZE - TRIM, TRIM : PATCH_SIZE - TRIM].cpu().numpy()

            y_end, x_end = min(y + STRIDE, h), min(x + STRIDE, w)
            score_sum[y:y_end, x:x_end] += center[: y_end - y, : x_end - x]
            weight_sum[y:y_end, x:x_end] += 1.0

    return score_sum / np.maximum(weight_sum, 1.0)

def main() -> None:
    profile = os.getenv("EADFLOW_BACKBONE", "openimages-300")
    stage_idx = int(os.getenv("EADFLOW_STAGE", "2"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wait_if_hot = create_thermal_waiter(target_temp=75)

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

    bank = build_memory_bank(backbone, train_paths, transform, device, stage_idx, wait_if_hot)
    maps, labels, is_reg_list, good_reg_pixels = [], [], [], []
    for p in test_paths:
        img_rgb = np.array(Image.open(p).convert("RGB"))
        smap = apply_roi_mask(
            predict_knn_map(backbone, img_rgb, transform, bank, device, stage_idx),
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
        wait_if_hot()

    pixel_th = float(np.percentile(np.concatenate(good_reg_pixels), 99.85))
    scores = np.array([get_region_based_score(m, pixel_th) for m in maps])
    labels_arr = np.array(labels)
    reg_mask = np.array(is_reg_list)

    print(
        f"[{profile} | Stage {stage_idx} | PatchCore-kNN (bank={bank.shape[0]}, k={KNN_K})] "
        f"pixel_th={pixel_th:.4f} | 全条件 AUROC: {roc_auc_score(labels_arr, scores):.4f} | "
        f"標準(regular) AUROC: {roc_auc_score(labels_arr[reg_mask], scores[reg_mask]):.4f}"
    )

if __name__ == "__main__":
    main()
