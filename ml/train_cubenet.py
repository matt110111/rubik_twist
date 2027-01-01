"""
Train CubeNet-DSNT: a compact (~85k param, ~170 KB float16) 7-keypoint Rubik's Cube
detector with Differentiable Spatial to Numerical Transform (DSNT) heatmaps + CoordConv.

Trains on Apple Silicon MPS (or CUDA/CPU), validates on synthetic & real photos,
folds BatchNorm into Conv weights, and exports pure Float16 weights for zero-dependency
in-browser JavaScript inference.
"""

import argparse
import json
import math
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, Dataset, DataLoader

ML_DIR = os.path.dirname(os.path.abspath(__file__))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from synth_cube import generate_sample, letterbox_image_and_kpts
from real_dataset_loader import (
    RealCubeDataset,
    load_real_dataset_entries,
    split_real_entries,
)

IMG_SIZE = 96
HM_SIZE = 24
NUM_KPTS = 7


def _gen_chunk(args):
    start_seed, count, out_size = args
    imgs = np.empty((count, out_size, out_size, 3), dtype=np.uint8)
    pres = np.empty((count,), dtype=np.float32)
    kpts = np.empty((count, NUM_KPTS, 2), dtype=np.float32)
    for i in range(count):
        im, p, kp = generate_sample(start_seed + i, out_size=out_size)
        imgs[i] = im
        pres[i] = p
        kpts[i] = kp
    return imgs, pres, kpts


def build_dataset(total_samples, base_seed, num_workers=8):
    t0 = time.time()
    chunk = math.ceil(total_samples / num_workers)
    tasks = []
    cur = 0
    while cur < total_samples:
        n = min(chunk, total_samples - cur)
        tasks.append((base_seed + cur, n, IMG_SIZE))
        cur += n

    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        results = list(ex.map(_gen_chunk, tasks))

    imgs = np.concatenate([r[0] for r in results], axis=0)
    pres = np.concatenate([r[1] for r in results], axis=0)
    kpts = np.concatenate([r[2] for r in results], axis=0)
    print(f"Generated {total_samples} samples in {time.time() - t0:.1f}s (pos={int(pres.sum())}/{total_samples})")
    return imgs, pres, kpts


class CubeArrayDataset(Dataset):
    def __init__(self, imgs, pres, kpts, augment=False):
        self.imgs = imgs
        self.pres = pres
        self.kpts = kpts
        self.augment = augment

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = self.imgs[idx].astype(np.float32) / 255.0
        p = self.pres[idx]
        kp = self.kpts[idx].copy()

        if self.augment:
            # Subtle brightness/contrast/channel jitter on-the-fly
            gain = np.random.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            bias = np.random.uniform(-0.05, 0.05, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img * gain + bias, 0.0, 1.0)

        # Normalize to [-1, 1] and CHW
        x = (img * 2.0 - 1.0).transpose(2, 0, 1)
        return torch.from_numpy(x), torch.tensor(p, dtype=torch.float32), torch.from_numpy(kp)


class ConvBNAct(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=s, padding=p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x):
        return F.relu6(self.bn(self.conv(x)), inplace=True)


class DSBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.dw = ConvBNAct(c_in, c_in, k=3, s=stride, p=1, groups=c_in)
        self.pw = ConvBNAct(c_in, c_out, k=1, s=1, p=0, groups=1)
        self.use_res = (stride == 1 and c_in == c_out)

    def forward(self, x):
        out = self.pw(self.dw(x))
        return out + x if self.use_res else out


class CubeNetDSNT(nn.Module):
    """
    Lightweight Depthwise-Separable FPN + CoordConv + DSNT 7-Keypoint Detector.
    Input:  (B, 3, 96, 96) normalized to [-1, 1] (CoordConv channels appended inside forward)
    Output:
      presence_logit: (B,)
      coords:         (B, 7, 2) in [0, 1]
      heatmaps:       (B, 7, 24, 24) probability distributions (sum=1 per keypoint)
    """

    def __init__(self):
        super().__init__()
        # Register static CoordConv grid (1, 2, 96, 96) and DSNT grid (24, 24)
        ys = torch.linspace(-1.0, 1.0, IMG_SIZE)
        xs = torch.linspace(-1.0, 1.0, IMG_SIZE)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        self.register_buffer('coord_grid', torch.stack([gx, gy], dim=0).unsqueeze(0))

        # Center of each 24x24 heatmap cell in [0, 1]
        hm_pts = (torch.arange(HM_SIZE, dtype=torch.float32) + 0.5) / HM_SIZE
        hmy, hmx = torch.meshgrid(hm_pts, hm_pts, indexing='ij')
        self.register_buffer('hm_x', hmx.contiguous().clone().view(1, 1, HM_SIZE, HM_SIZE))
        self.register_buffer('hm_y', hmy.contiguous().clone().view(1, 1, HM_SIZE, HM_SIZE))

        # Encoder
        self.stem = ConvBNAct(5, 24, k=3, s=2, p=1)        # -> 48x48
        self.s1_a = DSBlock(24, 32, stride=1)              # -> 48x48
        self.s1_b = DSBlock(32, 48, stride=2)              # -> 24x24 (feat24)
        self.s2_a = DSBlock(48, 48, stride=1)              # -> 24x24
        self.s2_b = DSBlock(48, 80, stride=2)              # -> 12x12 (feat12)
        self.s3_a = DSBlock(80, 80, stride=1)              # -> 12x12
        self.s3_b = DSBlock(80, 112, stride=2)             # -> 6x6
        self.s4_a = DSBlock(112, 112, stride=1)            # -> 6x6
        self.s4_b = DSBlock(112, 112, stride=1)            # -> 6x6

        # Presence head (Global Avg Pool -> MLP)
        self.pres_fc1 = nn.Linear(112, 32)
        self.pres_fc2 = nn.Linear(32, 1)

        # FPN Decoder -> 24x24 heatmaps
        self.lat6 = ConvBNAct(112, 48, k=1, s=1, p=0)
        self.lat12 = ConvBNAct(80, 48, k=1, s=1, p=0)
        self.dec12 = DSBlock(48, 48, stride=1)

        self.lat12_up = ConvBNAct(48, 32, k=1, s=1, p=0)
        self.lat24 = ConvBNAct(48, 32, k=1, s=1, p=0)
        self.dec24 = DSBlock(32, 32, stride=1)

        self.hm_head = nn.Conv2d(32, NUM_KPTS, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        b = x.shape[0]
        coords_ch = self.coord_grid.expand(b, -1, -1, -1)
        x = torch.cat([x, coords_ch], dim=1)

        x = self.stem(x)
        x = self.s1_a(x)
        f24 = self.s2_a(self.s1_b(x))
        f12 = self.s3_a(self.s2_b(f24))
        f6 = self.s4_b(self.s4_a(self.s3_b(f12)))

        # Presence
        gap = f6.mean(dim=(2, 3))
        pres_logit = self.pres_fc2(F.relu(self.pres_fc1(gap))).squeeze(-1)

        # FPN 6 -> 12 -> 24
        u12 = F.interpolate(self.lat6(f6), scale_factor=2, mode='nearest') + self.lat12(f12)
        d12 = self.dec12(u12)
        u24 = F.interpolate(self.lat12_up(d12), scale_factor=2, mode='nearest') + self.lat24(f24)
        d24 = self.dec24(u24)

        hm_logits = self.hm_head(d24)  # (B, 7, 24, 24)
        hm_probs = F.softmax(hm_logits.view(b, NUM_KPTS, -1), dim=-1).view(b, NUM_KPTS, HM_SIZE, HM_SIZE)

        exp_x = (hm_probs * self.hm_x).sum(dim=(2, 3))
        exp_y = (hm_probs * self.hm_y).sum(dim=(2, 3))
        coords = torch.stack([exp_x, exp_y], dim=-1)  # (B, 7, 2)
        return pres_logit, coords, hm_probs


def dsnt_kl_loss(hm_probs, target_kpts, hm_x, hm_y, sigma=1.15):
    """KL divergence regularization toward a tight 2D Gaussian centered at target_kpts."""
    tx = target_kpts[:, :, 0].unsqueeze(-1).unsqueeze(-1)  # (B, 7, 1, 1)
    ty = target_kpts[:, :, 1].unsqueeze(-1).unsqueeze(-1)
    dx = (hm_x - tx) * HM_SIZE
    dy = (hm_y - ty) * HM_SIZE
    target_hm = torch.exp(-0.5 * (dx * dx + dy * dy) / (sigma * sigma))
    target_hm = target_hm / (target_hm.sum(dim=(2, 3), keepdim=True) + 1e-8)
    kl = target_hm * (torch.log(target_hm + 1e-8) - torch.log(hm_probs + 1e-8))
    return kl.sum(dim=(2, 3)).mean()


def fuse_conv_bn(conv_bn: ConvBNAct):
    """Fold BatchNorm2d into Conv2d weights & bias for zero-BN browser inference."""
    w = conv_bn.conv.weight.detach().cpu().float()
    bn = conv_bn.bn
    gamma = bn.weight.detach().cpu().float()
    beta = bn.bias.detach().cpu().float()
    mean = bn.running_mean.detach().cpu().float()
    var = bn.running_var.detach().cpu().float()
    inv_std = gamma / torch.sqrt(var + bn.eps)

    fused_w = w * inv_std.view(-1, 1, 1, 1)
    fused_b = beta - mean * inv_std
    return fused_w.numpy(), fused_b.numpy()


def export_model_fp16(model: CubeNetDSNT, out_dir: str):
    """Export fused Float16 binary weights + JSON manifest for pure-JS browser inference."""
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    layers = []
    blobs = []
    byte_offset = 0

    def add_tensor(name, arr):
        nonlocal byte_offset
        arr16 = np.asarray(arr, dtype=np.float16).ravel()
        raw = arr16.tobytes()
        entry = {'name': name, 'shape': list(arr.shape), 'offset': byte_offset, 'length': int(arr16.size)}
        blobs.append(raw)
        byte_offset += len(raw)
        return entry

    def export_convbn(name, mod: ConvBNAct):
        w, b = fuse_conv_bn(mod)
        layers.append({
            'name': name,
            'type': 'conv2d',
            'stride': mod.conv.stride[0],
            'padding': mod.conv.padding[0],
            'groups': mod.conv.groups,
            'act': 'relu6',
            'weight': add_tensor(f'{name}.w', w),
            'bias': add_tensor(f'{name}.b', b),
        })

    def export_dsblock(name, blk: DSBlock):
        export_convbn(f'{name}.dw', blk.dw)
        export_convbn(f'{name}.pw', blk.pw)

    export_convbn('stem', model.stem)
    export_dsblock('s1_a', model.s1_a)
    export_dsblock('s1_b', model.s1_b)
    export_dsblock('s2_a', model.s2_a)
    export_dsblock('s2_b', model.s2_b)
    export_dsblock('s3_a', model.s3_a)
    export_dsblock('s3_b', model.s3_b)
    export_dsblock('s4_a', model.s4_a)
    export_dsblock('s4_b', model.s4_b)

    export_convbn('lat6', model.lat6)
    export_convbn('lat12', model.lat12)
    export_dsblock('dec12', model.dec12)
    export_convbn('lat12_up', model.lat12_up)
    export_convbn('lat24', model.lat24)
    export_dsblock('dec24', model.dec24)

    # Raw 1x1 conv heatmap head (no BN, no activation)
    layers.append({
        'name': 'hm_head',
        'type': 'conv2d',
        'stride': 1,
        'padding': 0,
        'groups': 1,
        'act': 'none',
        'weight': add_tensor('hm_head.w', model.hm_head.weight.detach().cpu().float().numpy()),
        'bias': add_tensor('hm_head.b', model.hm_head.bias.detach().cpu().float().numpy()),
    })

    # Presence MLP
    for lname, lin, act in [('pres_fc1', model.pres_fc1, 'relu'), ('pres_fc2', model.pres_fc2, 'none')]:
        layers.append({
            'name': lname,
            'type': 'linear',
            'act': act,
            'weight': add_tensor(f'{lname}.w', lin.weight.detach().cpu().float().numpy()),
            'bias': add_tensor(f'{lname}.b', lin.bias.detach().cpu().float().numpy()),
        })

    bin_path = os.path.join(out_dir, 'cubenet-v1.bin')
    json_path = os.path.join(out_dir, 'cubenet-v1.json')
    with open(bin_path, 'wb') as f:
        for b in blobs:
            f.write(b)

    manifest = {
        'version': 1,
        'imgSize': IMG_SIZE,
        'hmSize': HM_SIZE,
        'numKeypoints': NUM_KPTS,
        'vertexOrder': ['C', 'T', 'TR', 'BR', 'B', 'BL', 'TL'],
        'dtype': 'float16',
        'totalBytes': byte_offset,
        'layers': layers,
    }
    with open(json_path, 'w') as f:
        json.dump(manifest, f)

    print(f"Exported {bin_path} ({byte_offset / 1024:.1f} KB) and {json_path}")


@torch.no_grad()
def predict_real_image(model, device, img_path, out_vis_path):
    """Run CubeNet on a real RGB image and save a visual overlay to inspect alignment."""
    bgr = cv2.imread(img_path)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    canvas, _ = letterbox_image_and_kpts(rgb, None, out_size=IMG_SIZE)
    x = torch.from_numpy((canvas.astype(np.float32) / 255.0 * 2.0 - 1.0).transpose(2, 0, 1)).unsqueeze(0).to(device)

    model.eval()
    pres_logit, coords, _ = model(x)
    pres = float(torch.sigmoid(pres_logit)[0].cpu())
    kp = coords[0].cpu().numpy()  # in [0, 1] letterbox coords

    # Un-letterbox back to original image pixels
    scale = IMG_SIZE / max(w, h)
    nw = int(round(w * scale))
    nh = int(round(h * scale))
    pad_x = (IMG_SIZE - nw) // 2
    pad_y = (IMG_SIZE - nh) // 2

    pts = np.empty((7, 2), dtype=np.float32)
    pts[:, 0] = (kp[:, 0] * IMG_SIZE - pad_x) / scale
    pts[:, 1] = (kp[:, 1] * IMG_SIZE - pad_y) / scale

    vis = bgr.copy()
    pi = np.round(pts).astype(np.int32)
    outer = pi[[1, 2, 3, 4, 5, 6]]
    cv2.polylines(vis, [outer], True, (0, 215, 255), 2, cv2.LINE_AA)
    for idx in [2, 4, 6]:
        cv2.line(vis, tuple(pi[0]), tuple(pi[idx]), (0, 215, 255), 2, cv2.LINE_AA)

    # Also draw 3x3 grid lines on each of the 3 quads to inspect sticker alignment!
    quads = [(1, 2, 0, 6), (6, 0, 4, 5), (0, 2, 3, 4)]
    for (i00, i10, i11, i01) in quads:
        p00, p10, p11, p01 = pts[i00], pts[i10], pts[i11], pts[i01]
        for t in (1.0 / 3.0, 2.0 / 3.0):
            a = p00 + (p10 - p00) * t
            b = p01 + (p11 - p01) * t
            cv2.line(vis, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (240, 240, 240), 1, cv2.LINE_AA)
            c = p00 + (p01 - p00) * t
            d = p10 + (p11 - p10) * t
            cv2.line(vis, tuple(np.round(c).astype(int)), tuple(np.round(d).astype(int)), (240, 240, 240), 1, cv2.LINE_AA)

    labels = ['C', 'T', 'TR', 'BR', 'B', 'BL', 'TL']
    for j, p in enumerate(pi):
        col = (255, 190, 50) if j == 0 else (80, 245, 120)
        cv2.circle(vis, tuple(p), 4, col, -1, cv2.LINE_AA)
        cv2.putText(vis, labels[j], (int(p[0]) + 5, int(p[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, labels[j], (int(p[0]) + 5, int(p[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(vis, f"conf: {pres:.3f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, f"conf: {pres:.3f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 160), 1, cv2.LINE_AA)
    cv2.imwrite(out_vis_path, vis)
    print(f"Real test {os.path.basename(img_path)}: presence={pres:.4f} -> saved {out_vis_path}")
    return pres, pts


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    px_err = 0.0
    pos_n = 0
    pres_correct = 0
    total = 0
    for x, p, kp in loader:
        x, p, kp = x.to(device), p.to(device), kp.to(device)
        pred_pres, pred_kp, _ = model(x)
        pres_correct += int(((torch.sigmoid(pred_pres) > 0.5) == (p > 0.5)).sum().item())
        total += x.size(0)
        pos_mask = p > 0.5
        if pos_mask.any():
            diff = (pred_kp[pos_mask] - kp[pos_mask]) * IMG_SIZE
            dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
            px_err += float(dist.mean(dim=-1).sum().item())
            pos_n += int(pos_mask.sum().item())
    return (
        px_err / max(pos_n, 1),
        100.0 * pres_correct / max(total, 1),
        pos_n,
        total,
    )


@torch.no_grad()
def eval_real_dataset(model, device, real_dir):
    entries = load_real_dataset_entries(real_dir)
    if not entries:
        print(f"No labeled real entries found in {real_dir}/labels.json")
        return
    ds = RealCubeDataset(entries, augment=False, repeat=1)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    mean_px, pres_acc, pos_n, total = evaluate_loader(model, loader, device)
    print(f"Real dataset eval ({total} images, {pos_n} cubes): mean_err={mean_px:.2f}px (of 96), pres_acc={pres_acc:.2f}%")

    # Print per-image worst errors so glitch regressions jump right out
    model.eval()
    per_item = []
    for e in entries:
        bgr = cv2.imread(e['img_path'])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas, gt_kp = letterbox_image_and_kpts(
            rgb, e['kpts_px'].copy() if e['presence'] > 0.5 else None, out_size=IMG_SIZE
        )
        x = torch.from_numpy((canvas.astype(np.float32) / 255.0 * 2.0 - 1.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
        pl, pk, _ = model(x)
        pr = float(torch.sigmoid(pl)[0].cpu())
        err = float('nan')
        if e['presence'] > 0.5:
            diff = (pk[0].cpu().numpy() - gt_kp) * IMG_SIZE
            err = float(np.sqrt((diff * diff).sum(axis=-1)).mean())
        per_item.append((err if not math.isnan(err) else -1.0, e['id'], e['presence'], pr, e['glitch']))

    per_item.sort(reverse=True)
    print("Top worst real samples:")
    for err, iid, gt_p, pr, gl in per_item[:10]:
        tag = ' [GLITCH]' if gl else ''
        if gt_p > 0.5:
            print(f"  {iid}: err={err:.2f}px | pres={pr:.3f}{tag}")
        else:
            print(f"  {iid}: NEG | pres={pr:.3f}{tag}")


def main():
    parser = argparse.ArgumentParser(description='Train or fine-tune CubeNet-DSNT (synthetic + real collected data)')
    parser.add_argument('--resume', action='store_true', help='Fine-tune from ml/cubenet_v1.pt')
    parser.add_argument('--real-dir', default='ml/real_dataset', help='Directory containing collected real labels.json + images/')
    parser.add_argument('--real-ratio', type=float, default=0.30, help='Target fraction of training epoch from real labeled data (default: 0.30)')
    parser.add_argument('--epochs', type=int, default=None, help='Override epoch count')
    parser.add_argument('--eval-real', action='store_true', help='Evaluate current ml/cubenet_v1.pt on real dataset without training')
    args = parser.parse_args()

    resume = args.resume
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

    model = CubeNetDSNT().to(device)
    ckpt_path = 'ml/cubenet_v1.pt'
    if (resume or args.eval_real) and os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded checkpoint {ckpt_path}")

    if args.eval_real:
        eval_real_dataset(model, device, args.real_dir)
        return

    print(f"Training CubeNetDSNT on {device} (resume={resume})")

    real_entries = load_real_dataset_entries(args.real_dir)
    real_train_entries, real_val_entries = split_real_entries(real_entries) if real_entries else ([], [])

    n_train = 18000 if (resume and real_entries) else (22000 if resume else 34000)
    seed_base = 500000 if resume else 200000
    train_imgs, train_pres, train_kpts = build_dataset(n_train, base_seed=seed_base, num_workers=8)
    val_imgs, val_pres, val_kpts = build_dataset(2000, base_seed=970000, num_workers=8)

    synth_train_ds = CubeArrayDataset(train_imgs, train_pres, train_kpts, augment=True)
    real_val_loader = None

    if real_train_entries:
        # Upsample real labeled photos (with on-the-fly Pass 1 + Pass 2 geometric/photometric aug)
        # so real iPhone data makes up ~real_ratio of every epoch!
        target_real_samples = int(n_train * (args.real_ratio / max(1.0 - args.real_ratio, 0.05)))
        effective_base = sum(2 if e.get('glitch') else 1 for e in real_train_entries)
        repeat = max(1, min(400, round(target_real_samples / max(effective_base, 1))))
        real_train_ds = RealCubeDataset(real_train_entries, augment=True, repeat=repeat, glitch_boost=2)
        real_val_ds = RealCubeDataset(real_val_entries, augment=False, repeat=1)
        real_val_loader = DataLoader(real_val_ds, batch_size=64, shuffle=False, num_workers=0)
        train_ds = ConcatDataset([synth_train_ds, real_train_ds])
        print(
            f"Loaded {len(real_entries)} real labeled images "
            f"(train={len(real_train_entries)}, val={len(real_val_entries)}) -> "
            f"{len(real_train_ds)} augmented real samples/epoch (repeat={repeat}x)"
        )
    else:
        train_ds = synth_train_ds
        print(f"No labeled real images found in {args.real_dir}/labels.json (training on synthetic data only)")

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(CubeArrayDataset(val_imgs, val_pres, val_kpts, augment=False), batch_size=128, shuffle=False, num_workers=0)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} (~{n_params * 2 / 1024:.1f} KB FP16)")

    epochs = args.epochs or (12 if resume else 28)
    lr = 7e-4 if (resume and real_entries) else (9e-4 if resume else 2.5e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_score = 999.0
    best_val_err = 999.0
    best_state = None
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_seen = 0
        for x, p, kp in train_loader:
            x, p, kp = x.to(device), p.to(device), kp.to(device)
            opt.zero_grad(set_to_none=True)
            pred_pres, pred_kp, pred_hm = model(x)

            loss_pres = F.binary_cross_entropy_with_logits(pred_pres, p)
            pos_mask = p > 0.5
            if pos_mask.any():
                loss_xy = F.smooth_l1_loss(pred_kp[pos_mask], kp[pos_mask], beta=0.015) * 18.0
                loss_kl = dsnt_kl_loss(pred_hm[pos_mask], kp[pos_mask], model.hm_x, model.hm_y) * 0.15
                loss = loss_pres + loss_xy + loss_kl
            else:
                loss = loss_pres

            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * x.size(0)
            n_seen += x.size(0)
        sched.step()

        mean_px, pres_acc, _, _ = evaluate_loader(model, val_loader, device)
        score = mean_px
        real_str = ''
        if real_val_loader is not None:
            r_px, r_acc, r_pos, _ = evaluate_loader(model, real_val_loader, device)
            real_str = f" | real_err={r_px:.2f}px real_pres={r_acc:.1f}%"
            if r_pos >= 4:
                score = 0.40 * mean_px + 0.60 * r_px

        if score < best_score:
            best_score = score
            best_val_err = mean_px
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:2d}/{epochs} | loss={tr_loss/max(n_seen,1):.4f} | "
                f"val_err={mean_px:.2f}px (of 96) | pres_acc={pres_acc:.2f}%{real_str} | "
                f"elapsed={time.time()-t_start:.1f}s"
            )

    model.load_state_dict(best_state)
    torch.save(best_state, ckpt_path)
    print(f"Best validation keypoint error: {best_val_err:.2f} px on 96x96 ({best_val_err/IMG_SIZE*100:.2f}% of frame)")

    export_model_fp16(model, 'public/models')

    if real_entries:
        eval_real_dataset(model, device, args.real_dir)

    # Test directly on the user's real untouched GAN cube photos if present in scratch
    scratch = '/Users/matthew/.gemini/antigravity-cli/brain/6e86035e-5b6e-4d6d-905a-fff766834508/scratch'
    for name in ['real_photo1.png', 'real_photo2.png']:
        src = os.path.join(scratch, name)
        if os.path.exists(src):
            out = os.path.join(scratch, name.replace('.png', '_pred.png'))
            predict_real_image(model, device, src, out)


if __name__ == '__main__':
    main()
