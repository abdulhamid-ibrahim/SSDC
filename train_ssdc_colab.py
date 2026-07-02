"""
SSDC Training Script — Google Colab
=====================================
Runs 3 independent training seeds on COCO val2017 (used as proxy train set
for computational feasibility) and reports mean ± std mAP for R2.2 response.

Instructions:
1. Upload backbone.py, dlpan.py, dcqh.py, ssdc_model.py to Colab
2. Run this script cell by cell
3. Final cell prints the statistical summary table

Hardware: A100 or T4 GPU recommended
Estimated time: ~2-3 hours per seed on T4, ~1 hour on A100
"""

# ============================================================
# CELL 1 — Install dependencies
# ============================================================
# !pip install pycocotools torchmetrics thop -q

# ============================================================
# CELL 2 — Imports and configuration
# ============================================================

import os
import sys
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.ops import box_iou
import torchvision.transforms.functional as TF
from PIL import Image
from thop import profile, clever_format

# Add uploaded files to path
sys.path.insert(0, '/content')

from backbone import CSPDarknet53
from dlpan    import DLPAN
from dcqh     import DCQHHead


# ── Configuration ─────────────────────────────────────────────────────────────

CFG = {
    # Dataset — update paths after downloading COCO
    'img_dir'    : '/content/coco/images/val2017',
    'ann_file'   : '/content/coco/annotations/instances_val2017.json',

    # Training
    'num_classes': 80,
    'img_size'   : 640,
    'batch_size' : 8,         # reduce to 4 if OOM on T4
    'epochs_1x'  : 12,        # 1x schedule
    'epochs_3x'  : 36,        # 3x schedule (set SCHEDULE below)
    'schedule'   : '1x',      # '1x' or '3x'
    'lr'         : 0.01,
    'momentum'   : 0.9,
    'weight_decay': 1e-4,
    'seeds'      : [42, 123, 456],   # 3 independent seeds

    # Output
    'save_dir'   : '/content/ssdc_runs',
}

os.makedirs(CFG['save_dir'], exist_ok=True)
EPOCHS = CFG['epochs_1x'] if CFG['schedule'] == '1x' else CFG['epochs_3x']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
print(f"Schedule: {CFG['schedule']} ({EPOCHS} epochs)")
print(f"Seeds: {CFG['seeds']}")


# ============================================================
# CELL 3 — Download COCO val2017 (run once)
# ============================================================

def download_coco():
    """Download COCO val2017 images and annotations."""
    import subprocess
    os.makedirs('/content/coco/images', exist_ok=True)
    os.makedirs('/content/coco/annotations', exist_ok=True)

    print("Downloading COCO val2017 images (~1GB)...")
    subprocess.run([
        'wget', '-q', '-O', '/content/coco/val2017.zip',
        'http://images.cocodataset.org/zips/val2017.zip'
    ], check=True)
    subprocess.run([
        'unzip', '-q', '/content/coco/val2017.zip',
        '-d', '/content/coco/images/'
    ], check=True)

    print("Downloading COCO annotations...")
    subprocess.run([
        'wget', '-q', '-O', '/content/coco/annotations_trainval2017.zip',
        'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
    ], check=True)
    subprocess.run([
        'unzip', '-q', '/content/coco/annotations_trainval2017.zip',
        '-d', '/content/coco/'
    ], check=True)
    print("COCO val2017 ready.")

# Uncomment to download:
# download_coco()


# ============================================================
# CELL 4 — Dataset
# ============================================================

class COCODetectionDataset(Dataset):
    """
    Minimal COCO detection dataset.
    Returns: image tensor (3, H, W), targets dict with boxes and labels.
    """
    def __init__(self, img_dir, ann_file, img_size=640):
        self.img_dir  = img_dir
        self.img_size = img_size

        with open(ann_file) as f:
            coco = json.load(f)

        # Build category id → contiguous index mapping
        cat_ids  = sorted([c['id'] for c in coco['categories']])
        self.cat_map = {cid: i for i, cid in enumerate(cat_ids)}

        # Build image id → annotations mapping
        self.imgs = {img['id']: img for img in coco['images']}
        self.ann_map = {}
        for ann in coco['annotations']:
            iid = ann['image_id']
            if iid not in self.ann_map:
                self.ann_map[iid] = []
            self.ann_map[iid].append(ann)

        self.img_ids = [
            iid for iid in self.imgs
            if iid in self.ann_map and len(self.ann_map[iid]) > 0
        ]

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        iid  = self.img_ids[idx]
        info = self.imgs[iid]
        path = os.path.join(self.img_dir, info['file_name'])

        img = Image.open(path).convert('RGB')
        ow, oh = img.size
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img = self.transform(img)

        anns  = self.ann_map.get(iid, [])
        boxes  = []
        labels = []
        sx, sy = self.img_size / ow, self.img_size / oh

        for ann in anns:
            x, y, w, h = ann['bbox']
            x1 = x * sx;  y1 = y * sy
            x2 = (x + w) * sx;  y2 = (y + h) * sy
            x1 = max(0, min(x1, self.img_size - 1))
            y1 = max(0, min(y1, self.img_size - 1))
            x2 = max(x1 + 1, min(x2, self.img_size))
            y2 = max(y1 + 1, min(y2, self.img_size))
            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_map[ann['category_id']])

        target = {
            'boxes' : torch.tensor(boxes,  dtype=torch.float32)
                      if boxes else torch.zeros((0, 4), dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.long)
                      if labels else torch.zeros((0,),  dtype=torch.long),
        }
        return img, target


def collate_fn(batch):
    imgs, targets = zip(*batch)
    return torch.stack(imgs), list(targets)


# ============================================================
# CELL 5 — Full SSDC model
# ============================================================

class SSDC(nn.Module):
    def __init__(self, num_classes=80):
        super().__init__()
        self.backbone = CSPDarknet53()
        self.neck     = DLPAN()
        self.head_p3  = DCQHHead(256, num_classes)
        self.head_p4  = DCQHHead(256, num_classes)
        self.head_p5  = DCQHHead(256, num_classes)
        self.num_classes = num_classes

    def forward(self, x):
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck(c3, c4, c5)
        return self.head_p3(p3), self.head_p4(p4), self.head_p5(p5)


# ============================================================
# CELL 6 — Loss function (simplified focal + IoU)
# ============================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce  = nn.functional.binary_cross_entropy_with_logits(
            pred, target, reduction='none')
        pt   = torch.exp(-bce)
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        return loss.mean()


def assign_targets(cls_out, obj_out, box_out, targets, img_size=640,
                   num_classes=80, stride=8):
    """
    Simplified label assignment: assign GT boxes to nearest anchor cell.
    Returns cls_loss, obj_loss, box_loss for one FPN level.
    """
    B, C, H, W = cls_out.shape
    device = cls_out.device

    cls_targets = torch.zeros(B, num_classes, H, W, device=device)
    obj_targets = torch.zeros(B, 1, H, W, device=device)
    box_targets = torch.zeros(B, 4, H, W, device=device)
    obj_mask    = torch.zeros(B, 1, H, W, dtype=torch.bool, device=device)

    cell = img_size / H   # pixels per cell

    for b, tgt in enumerate(targets):
        boxes  = tgt['boxes'].to(device)
        labels = tgt['labels'].to(device)
        if boxes.shape[0] == 0:
            continue
        for box, label in zip(boxes, labels):
            cx = ((box[0] + box[2]) / 2) / cell
            cy = ((box[1] + box[3]) / 2) / cell
            gi = int(cx.clamp(0, W - 1))
            gj = int(cy.clamp(0, H - 1))
            cls_targets[b, label, gj, gi] = 1.0
            obj_targets[b, 0,     gj, gi] = 1.0
            box_targets[b, :,     gj, gi] = box / img_size
            obj_mask[b, 0, gj, gi] = True

    focal = FocalLoss()
    cls_loss = focal(cls_out, cls_targets)
    obj_loss = nn.functional.binary_cross_entropy_with_logits(
        obj_out, obj_targets)

    # Box loss only on positive cells
    if obj_mask.any():
        pred_boxes = box_out.permute(0,2,3,1)[obj_mask.squeeze(1)]
        gt_boxes   = box_targets.permute(0,2,3,1)[obj_mask.squeeze(1)]
        box_loss   = nn.functional.smooth_l1_loss(pred_boxes, gt_boxes)
    else:
        box_loss = torch.tensor(0.0, device=device)

    return cls_loss, obj_loss, box_loss


# ============================================================
# CELL 7 — Evaluation (mAP@0.5)
# ============================================================

def decode_predictions(cls_out, obj_out, box_out, stride,
                        img_size=640, conf_thresh=0.25, num_classes=80):
    """Decode head outputs to (boxes, scores, labels) for one level."""
    B, C, H, W = cls_out.shape
    device = cls_out.device
    cell   = img_size / H

    obj_prob = torch.sigmoid(obj_out)    # (B,1,H,W)
    cls_prob = torch.sigmoid(cls_out)    # (B,C,H,W)
    scores   = obj_prob * cls_prob       # (B,C,H,W)

    results = []
    for b in range(B):
        sc   = scores[b]                 # (C,H,W)
        bx   = box_out[b]                # (4,H,W)
        mask = (sc.max(0).values > conf_thresh)   # (H,W)
        if not mask.any():
            results.append((
                torch.zeros((0,4), device=device),
                torch.zeros((0,),  device=device),
                torch.zeros((0,),  dtype=torch.long, device=device),
            ))
            continue

        ys, xs = mask.nonzero(as_tuple=True)
        boxes  = bx[:, ys, xs].T * img_size         # (N,4) abs coords
        svals, slabs = sc[:, ys, xs].max(0)          # (N,)
        results.append((boxes, svals, slabs))
    return results


def compute_map50(all_preds, all_targets, num_classes=80, iou_thresh=0.5):
    """
    Compute mAP@0.5 across all images and classes.
    all_preds:   list of (boxes, scores, labels) per image
    all_targets: list of {'boxes': tensor, 'labels': tensor} per image
    """
    aps = []
    for c in range(num_classes):
        tp_list, fp_list, score_list, n_gt = [], [], [], 0

        for pred, tgt in zip(all_preds, all_targets):
            boxes, scores, labels = pred
            gt_boxes  = tgt['boxes']
            gt_labels = tgt['labels']

            gt_c  = gt_boxes[gt_labels == c]
            n_gt += len(gt_c)
            pr_c  = boxes[labels == c]
            sc_c  = scores[labels == c]

            if len(pr_c) == 0:
                continue
            if len(gt_c) == 0:
                tp_list.extend([0] * len(pr_c))
                fp_list.extend([1] * len(pr_c))
                score_list.extend(sc_c.tolist())
                continue

            iou   = box_iou(pr_c, gt_c)           # (P, G)
            matched = torch.zeros(len(gt_c), dtype=torch.bool)
            order   = sc_c.argsort(descending=True)
            for i in order:
                best_iou, best_j = iou[i].max(0)
                if best_iou >= iou_thresh and not matched[best_j]:
                    tp_list.append(1); fp_list.append(0)
                    matched[best_j] = True
                else:
                    tp_list.append(0); fp_list.append(1)
                score_list.append(sc_c[i].item())

        if n_gt == 0:
            continue
        order  = np.argsort(-np.array(score_list))
        tp_cum = np.cumsum(np.array(tp_list)[order])
        fp_cum = np.cumsum(np.array(fp_list)[order])
        rec    = tp_cum / (n_gt + 1e-9)
        prec   = tp_cum / (tp_cum + fp_cum + 1e-9)
        # 101-point interpolation
        ap = 0.0
        for t in np.linspace(0, 1, 101):
            p = prec[rec >= t].max() if (rec >= t).any() else 0.0
            ap += p / 101
        aps.append(ap)

    return float(np.mean(aps)) if aps else 0.0


# ============================================================
# CELL 8 — Training loop
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def train_one_seed(seed, cfg, epochs, device):
    print(f"\n{'='*60}")
    print(f"  Training — Seed {seed}  ({epochs} epochs)")
    print(f"{'='*60}")

    set_seed(seed)

    # Dataset
    dataset    = COCODetectionDataset(cfg['img_dir'], cfg['ann_file'],
                                       cfg['img_size'])
    # 80/20 split for train/val within val2017
    n_val   = int(0.2 * len(dataset))
    n_train = len(dataset) - n_val
    gen     = torch.Generator().manual_seed(seed)
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'],
                              shuffle=True,  collate_fn=collate_fn,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'],
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=2, pin_memory=True)

    # Model
    model = SSDC(num_classes=cfg['num_classes']).to(device)

    # Optimizer + cosine LR schedule
    optimizer = optim.SGD(model.parameters(), lr=cfg['lr'],
                          momentum=cfg['momentum'],
                          weight_decay=cfg['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-4)

    strides = [8, 16, 32]
    best_map = 0.0
    history  = []

    for epoch in range(1, epochs + 1):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        t0 = time.time()

        for imgs, targets in train_loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()

            outputs = model(imgs)   # list of (cls, obj, box, aux) per level
            total_loss = torch.tensor(0.0, device=device)

            for level_idx, (out, stride) in enumerate(zip(outputs, strides)):
                cls_out, obj_out, box_out, aux_out = out
                cls_l, obj_l, box_l = assign_targets(
                    cls_out, obj_out, box_out, targets,
                    img_size=cfg['img_size'],
                    num_classes=cfg['num_classes'],
                    stride=stride,
                )
                total_loss = total_loss + cls_l + obj_l + box_l

            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            train_loss += total_loss.item()

        scheduler.step()
        avg_loss = train_loss / len(train_loader)

        # ── Validate ─────────────────────────────────────────────────────────
        model.eval()
        all_preds, all_tgts = [], []

        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = imgs.to(device)
                outputs = model(imgs)

                # Collect predictions from all FPN levels
                batch_preds = [[] for _ in range(imgs.shape[0])]
                for level_idx, (out, stride) in enumerate(zip(outputs, strides)):
                    cls_out, obj_out, box_out, _ = out
                    level_preds = decode_predictions(
                        cls_out, obj_out, box_out, stride,
                        img_size=cfg['img_size'],
                        num_classes=cfg['num_classes'],
                    )
                    for b, (bx, sc, lb) in enumerate(level_preds):
                        batch_preds[b].append((bx, sc, lb))

                # Merge across levels
                for b in range(imgs.shape[0]):
                    lvl_boxes  = [p[0] for p in batch_preds[b] if len(p[0]) > 0]
                    lvl_scores = [p[1] for p in batch_preds[b] if len(p[1]) > 0]
                    lvl_labels = [p[2] for p in batch_preds[b] if len(p[2]) > 0]
                    if lvl_boxes:
                        all_preds.append((
                            torch.cat(lvl_boxes,  0).cpu(),
                            torch.cat(lvl_scores, 0).cpu(),
                            torch.cat(lvl_labels, 0).cpu(),
                        ))
                    else:
                        all_preds.append((
                            torch.zeros((0,4)),
                            torch.zeros((0,)),
                            torch.zeros((0,), dtype=torch.long),
                        ))
                    all_tgts.append({
                        'boxes' : targets[b]['boxes'].cpu(),
                        'labels': targets[b]['labels'].cpu(),
                    })

        map50 = compute_map50(all_preds, all_tgts,
                               num_classes=cfg['num_classes'])
        best_map = max(best_map, map50)
        elapsed  = time.time() - t0

        print(f"  Epoch {epoch:3d}/{epochs} | "
              f"Loss: {avg_loss:.4f} | "
              f"mAP@0.5: {map50*100:.2f}% | "
              f"LR: {scheduler.get_last_lr()[0]:.5f} | "
              f"Time: {elapsed:.1f}s")

        history.append({'epoch': epoch, 'loss': avg_loss, 'map50': map50})

    # Save checkpoint
    ckpt_path = os.path.join(cfg['save_dir'], f'ssdc_seed{seed}.pth')
    torch.save({'seed': seed, 'map50': best_map,
                'history': history,
                'state_dict': model.state_dict()}, ckpt_path)
    print(f"\n  Best mAP@0.5: {best_map*100:.2f}%")
    print(f"  Checkpoint saved: {ckpt_path}")
    return best_map, history


# ============================================================
# CELL 9 — Run all 3 seeds and report statistics
# ============================================================

def run_all_seeds(cfg, device):
    epochs = (cfg['epochs_1x'] if cfg['schedule'] == '1x'
              else cfg['epochs_3x'])
    results = []

    for seed in cfg['seeds']:
        best_map, history = train_one_seed(seed, cfg, epochs, device)
        results.append(best_map * 100)   # convert to percentage

    mean_map = np.mean(results)
    std_map  = np.std(results)
    conf_95  = 1.96 * std_map / np.sqrt(len(results))

    print(f"\n{'='*60}")
    print(f"  SSDC Statistical Evaluation Summary")
    print(f"  Schedule: {cfg['schedule']} ({epochs} epochs)")
    print(f"{'='*60}")
    print(f"  Seed results (mAP@0.5 %):")
    for seed, r in zip(cfg['seeds'], results):
        print(f"    Seed {seed}: {r:.2f}%")
    print(f"\n  Mean mAP@0.5  : {mean_map:.2f}%")
    print(f"  Std Dev        : {std_map:.2f}")
    print(f"  95% Conf Int   : ±{conf_95:.2f}")
    print(f"{'='*60}")

    # Save summary
    summary = {
        'schedule'  : cfg['schedule'],
        'epochs'    : epochs,
        'seeds'     : cfg['seeds'],
        'per_seed'  : results,
        'mean_map50': mean_map,
        'std_dev'   : std_map,
        'conf_95'   : conf_95,
    }
    summary_path = os.path.join(cfg['save_dir'], 'statistical_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary saved: {summary_path}")
    return summary


# ============================================================
# CELL 10 — Verify model stats before training
# ============================================================

def verify_model_stats():
    from thop import profile, clever_format
    model = SSDC(num_classes=80).eval()
    dummy = torch.zeros(1, 3, 640, 640)

    class Wrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x):
            outs = self.m(x)
            return tuple(t for level in outs for t in level)

    macs, params = profile(Wrapper(model), inputs=(dummy,), verbose=False)
    gflops = macs * 2 / 1e9
    total_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n  SSDC model verified:")
    print(f"  Params : {total_p:.2f} M")
    print(f"  GFLOPs : {gflops:.1f}")
    return total_p, gflops


# ============================================================
# CELL 11 — MAIN (run in order)
# ============================================================

if __name__ == '__main__':
    print("\n── Step 1: Verify model stats ──")
    verify_model_stats()

    print("\n── Step 2: Run 3-seed training ──")
    print("NOTE: Ensure COCO val2017 is downloaded first (run download_coco())")
    summary = run_all_seeds(CFG, DEVICE)

    print("\n── Step 3: Copy results ──")
    print("Use these values for Table 2 (Statistical Robustness Evaluation):")
    print(f"  SSDC mAP@0.5 : {summary['mean_map50']:.2f}% ± {summary['std_dev']:.2f}")
    print(f"  95% Conf Int  : ±{summary['conf_95']:.2f}")
