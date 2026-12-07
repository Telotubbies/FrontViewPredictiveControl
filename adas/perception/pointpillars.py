"""PointPillars 3D LiDAR detector (pure PyTorch, no custom CUDA ops) [SIM-CARLA, not validated].

Adapted from https://github.com/zhulf0804/PointPillars (MIT, (c) 2023 ZhuLifa; model/anchors/loss
logic unchanged, KITTI-trained weights `pretrained/epoch_160.pth` load as-is). Changes: hard
voxelisation and axis-aligned BEV NMS are written in torch/torchvision (the original needs nvcc),
and a CARLA-frame adapter (`PointPillarsDetector`).

Frames: the network uses the KITTI LiDAR frame (x forward, y LEFT, z up, origin 1.73 m above the
ground). The stack/CARLA LiDAR frame is y RIGHT, origin LIDAR_H above the actor origin (= ground),
so y -> -y, yaw -> -yaw and z += GROUND_SHIFT. Boxes are (x, y, z_bottom_center, w, l, h, yaw) with w
along y and l along x, as in the original.
"""
from __future__ import annotations


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KITTI_CLASSES = ("Pedestrian", "Cyclist", "Car")
PC_RANGE = (0.0, -39.68, -3.0, 69.12, 39.68, 1.0)
VOXEL = (0.16, 0.16, 4.0)
GROUND_SHIFT = 0.27       # [m] KITTI sensor is 1.73 m above ground, the CARLA rig 2.0 m


def limit_period(val, offset=0.5, period=np.pi):
    return val - torch.floor(val / period + offset) * period if torch.is_tensor(val) \
        else val - np.floor(val / period + offset) * period


# ----------------------------------------------------------------------------- voxelisation

def voxelize(pts: torch.Tensor, vs=VOXEL, rng=PC_RANGE, max_pts: int = 32, max_vox: int = 40000):
    """Hard voxelisation. pts (n, 4) -> voxels (V, max_pts, 4), coors (V, 3) as (x, y, z), counts (V,)."""
    lo = pts.new_tensor(rng[:3])
    hi = pts.new_tensor(rng[3:])
    m = ((pts[:, :3] >= lo) & (pts[:, :3] < hi)).all(1)
    pts = pts[m]
    if len(pts) == 0:
        z = pts.new_zeros
        return z((0, max_pts, 4)), pts.new_zeros((0, 3), dtype=torch.long), pts.new_zeros((0,), dtype=torch.long)
    c = torch.floor((pts[:, :3] - lo) / pts.new_tensor(vs)).long()
    nx = int(round((rng[3] - rng[0]) / vs[0]))
    ny = int(round((rng[4] - rng[1]) / vs[1]))
    c[:, 0].clamp_(0, nx - 1)
    c[:, 1].clamp_(0, ny - 1)
    key = c[:, 0] * ny + c[:, 1]
    key, order = torch.sort(key, stable=True)
    pts, c = pts[order], c[order]
    uniq, inv, cnt = torch.unique_consecutive(key, return_inverse=True, return_counts=True)
    start = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(len(key), device=pts.device) - start[inv]
    keep = (rank < max_pts) & (inv < max_vox)
    nv = min(len(uniq), max_vox)
    voxels = pts.new_zeros((nv, max_pts, 4))
    voxels[inv[keep], rank[keep]] = pts[keep]
    coors = c[start[:nv]]
    return voxels, coors, torch.clamp(cnt[:nv], max=max_pts)


class PillarEncoder(nn.Module):
    def __init__(self, voxel_size, point_cloud_range, in_channel, out_channel):
        super().__init__()
        self.out_channel = out_channel
        self.vx, self.vy = voxel_size[0], voxel_size[1]
        self.x_offset = voxel_size[0] / 2 + point_cloud_range[0]
        self.y_offset = voxel_size[1] / 2 + point_cloud_range[1]
        self.x_l = int((point_cloud_range[3] - point_cloud_range[0]) / voxel_size[0])
        self.y_l = int((point_cloud_range[4] - point_cloud_range[1]) / voxel_size[1])
        self.conv = nn.Conv1d(in_channel, out_channel, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_channel, eps=1e-3, momentum=0.01)

    def forward(self, pillars, coors_batch, npoints_per_pillar, batch_size: int):
        device = pillars.device
        npts = npoints_per_pillar.clamp(min=1)
        offset_pt_center = pillars[:, :, :3] - torch.sum(pillars[:, :, :3], dim=1, keepdim=True) / npts[:, None, None]
        x_off = pillars[:, :, :1] - (coors_batch[:, None, 1:2] * self.vx + self.x_offset)
        y_off = pillars[:, :, 1:2] - (coors_batch[:, None, 2:3] * self.vy + self.y_offset)
        features = torch.cat([pillars, offset_pt_center, x_off, y_off], dim=-1)
        features[:, :, 0:1] = x_off
        features[:, :, 1:2] = y_off
        ids = torch.arange(0, pillars.size(1), device=device)
        mask = (ids[None, :] < npoints_per_pillar[:, None]).float()
        features = features * mask[:, :, None]
        features = features.permute(0, 2, 1).contiguous()
        features = F.relu(self.bn(self.conv(features)))
        pooled = torch.max(features, dim=-1)[0]
        canvas = torch.zeros((batch_size, self.x_l, self.y_l, self.out_channel), dtype=pooled.dtype, device=device)
        canvas[coors_batch[:, 0], coors_batch[:, 1], coors_batch[:, 2]] = pooled
        return canvas.permute(0, 3, 2, 1).contiguous()          # (bs, C, y_l, x_l)


class Backbone(nn.Module):
    def __init__(self, in_channel, out_channels, layer_nums, layer_strides=(2, 2, 2)):
        super().__init__()
        self.multi_blocks = nn.ModuleList()
        for i in range(len(layer_strides)):
            blocks = [nn.Conv2d(in_channel, out_channels[i], 3, stride=layer_strides[i], bias=False, padding=1),
                      nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)]
            for _ in range(layer_nums[i]):
                blocks += [nn.Conv2d(out_channels[i], out_channels[i], 3, bias=False, padding=1),
                           nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)]
            in_channel = out_channels[i]
            self.multi_blocks.append(nn.Sequential(*blocks))

    def forward(self, x):
        outs = []
        for b in self.multi_blocks:
            x = b(x)
            outs.append(x)
        return outs


class Neck(nn.Module):
    def __init__(self, in_channels, upsample_strides, out_channels):
        super().__init__()
        self.decoder_blocks = nn.ModuleList()
        for i in range(len(in_channels)):
            self.decoder_blocks.append(nn.Sequential(
                nn.ConvTranspose2d(in_channels[i], out_channels[i], upsample_strides[i], stride=upsample_strides[i], bias=False),
                nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)))

    def forward(self, x):
        return torch.cat([b(x[i]) for i, b in enumerate(self.decoder_blocks)], dim=1)


class Head(nn.Module):
    def __init__(self, in_channel, n_anchors, n_classes):
        super().__init__()
        self.conv_cls = nn.Conv2d(in_channel, n_anchors * n_classes, 1)
        self.conv_reg = nn.Conv2d(in_channel, n_anchors * 7, 1)
        self.conv_dir_cls = nn.Conv2d(in_channel, n_anchors * 2, 1)

    def forward(self, x):
        return self.conv_cls(x), self.conv_reg(x), self.conv_dir_cls(x)


# ----------------------------------------------------------------------------- anchors / boxes

class Anchors:
    def __init__(self, ranges, sizes, rotations):
        self.ranges, self.sizes, self.rotations = ranges, sizes, rotations

    def get_anchors(self, fm, rng, size, rotations):
        dev = fm.device
        xc = torch.linspace(rng[0], rng[3], int(fm[1]) + 1, device=dev)
        yc = torch.linspace(rng[1], rng[4], int(fm[0]) + 1, device=dev)
        zc = torch.linspace(rng[2], rng[5], 2, device=dev)
        xc = xc[:int(fm[1])] + (xc[1] - xc[0]) / 2
        yc = yc[:int(fm[0])] + (yc[1] - yc[0]) / 2
        zc = zc[:1] + (zc[1] - zc[0]) / 2
        mg = list(torch.meshgrid(xc, yc, zc, rotations, indexing="ij"))
        mg = [m[..., None] for m in mg]
        sz = size[None, None, None, None, :].repeat([int(fm[1]), int(fm[0]), 1, len(rotations), 1])
        mg.insert(3, sz)
        return torch.cat(mg, dim=-1).permute(2, 1, 0, 3, 4).contiguous().squeeze(0)

    def get_multi_anchors(self, fm):
        dev = fm.device
        out = []
        for r, s in zip(self.ranges, self.sizes):
            a = self.get_anchors(fm, r, torch.tensor(s, device=dev), torch.tensor(self.rotations, device=dev))
            out.append(a[:, :, None, :, :])
        return torch.cat(out, dim=2)


def anchors2bboxes(anchors, deltas):
    da = torch.sqrt(anchors[:, 3] ** 2 + anchors[:, 4] ** 2)
    x = deltas[:, 0] * da + anchors[:, 0]
    y = deltas[:, 1] * da + anchors[:, 1]
    z = deltas[:, 2] * anchors[:, 5] + anchors[:, 2] + anchors[:, 5] / 2
    w = anchors[:, 3] * torch.exp(deltas[:, 3])
    l = anchors[:, 4] * torch.exp(deltas[:, 4])
    h = anchors[:, 5] * torch.exp(deltas[:, 5])
    return torch.stack([x, y, z - h / 2, w, l, h, anchors[:, 6] + deltas[:, 6]], dim=1)


def bboxes2deltas(b, a):
    da = torch.sqrt(a[:, 3] ** 2 + a[:, 4] ** 2)
    zb, za = b[:, 2] + b[:, 5] / 2, a[:, 2] + a[:, 5] / 2
    return torch.stack([(b[:, 0] - a[:, 0]) / da, (b[:, 1] - a[:, 1]) / da, (zb - za) / a[:, 5],
                        torch.log(b[:, 3] / a[:, 3]), torch.log(b[:, 4] / a[:, 4]), torch.log(b[:, 5] / a[:, 5]),
                        b[:, 6] - a[:, 6]], dim=1)


def nearest_bev(b):
    bev = b[:, [0, 1, 3, 4]].clone()
    ang = limit_period(b[:, 6], 0.5, np.pi)
    bev = torch.where(torch.abs(ang[:, None]) > np.pi / 4, bev[:, [0, 1, 3, 2]], bev)
    return torch.cat([bev[:, :2] - bev[:, 2:] / 2, bev[:, :2] + bev[:, 2:] / 2], dim=-1)


def iou2d_nearest(b1, b2):
    a, b = nearest_bev(b1), nearest_bev(b2)
    x1 = torch.maximum(a[:, 0][:, None], b[:, 0][None]); y1 = torch.maximum(a[:, 1][:, None], b[:, 1][None])
    x2 = torch.minimum(a[:, 2][:, None], b[:, 2][None]); y2 = torch.minimum(a[:, 3][:, None], b[:, 3][None])
    inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    ar_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ar_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (ar_a[:, None] + ar_b[None] - inter + 1e-8)


def anchor_target(batched_anchors, batched_gt_bboxes, batched_gt_labels, assigners, nclasses):
    """Per-anchor class / regression / direction targets (logic of the original)."""
    outs = {k: [] for k in ("labels", "label_w", "reg", "reg_w", "dir", "dir_w")}
    for anchors, gt_b, gt_l in zip(batched_anchors, batched_gt_bboxes, batched_gt_labels):
        d1, d2, d3, d4, d5 = anchors.size()
        per = {k: [] for k in outs}
        for j, asg in enumerate(assigners):
            cur = anchors[:, :, j, :, :].reshape(-1, 7)
            lab = torch.zeros_like(cur[:, 0], dtype=torch.long) + nclasses
            lw, rw, dw = torch.zeros_like(cur[:, 0]), torch.zeros_like(cur[:, 0]), torch.zeros_like(cur[:, 0])
            reg, dirl = torch.zeros_like(cur), torch.zeros_like(cur[:, 0], dtype=torch.long)
            if len(gt_b):
                ov = iou2d_nearest(gt_b, cur)
                mx, mxi = torch.max(ov, dim=0)
                gmx, _ = torch.max(ov, dim=1)
                assigned = -torch.ones_like(cur[:, 0], dtype=torch.long)
                assigned[mx < asg["neg_iou_thr"]] = 0
                assigned[mx >= asg["pos_iou_thr"]] = mxi[mx >= asg["pos_iou_thr"]] + 1
                for i in range(len(gt_b)):
                    if gmx[i] >= asg["min_iou_thr"]:
                        assigned[ov[i] == gmx[i]] = i + 1
            else:
                assigned = torch.zeros_like(cur[:, 0], dtype=torch.long)
            pos, neg = assigned > 0, assigned == 0
            if pos.any():
                lab[pos] = gt_l[assigned[pos] - 1].long()
                tgt = gt_b[assigned[pos] - 1]
                reg[pos] = bboxes2deltas(tgt, cur[pos])
                dt = torch.floor(limit_period(tgt[:, 6], 0, 2 * np.pi) / np.pi).long()
                dirl[pos] = torch.clamp(dt, 0, 1)
            lw[pos], lw[neg], rw[pos], dw[pos] = 1, 1, 1, 1
            for k, v, sh in (("labels", lab, (d1, d2, 1, d4)), ("label_w", lw, (d1, d2, 1, d4)),
                             ("reg", reg, (d1, d2, 1, d4, -1)), ("reg_w", rw, (d1, d2, 1, d4)),
                             ("dir", dirl, (d1, d2, 1, d4)), ("dir_w", dw, (d1, d2, 1, d4))):
                per[k].append(v.reshape(sh))
        for k in outs:
            c = torch.cat(per[k], dim=-3 if k == "reg" else -2)
            outs[k].append(c.reshape(-1, d5) if k == "reg" else c.reshape(-1))
    return {k: torch.stack(v, 0) for k, v in outs.items()}


def nms_aabb(boxes: torch.Tensor, scores: torch.Tensor, thr: float) -> torch.Tensor:
    """Greedy NMS on (n, 4) x1y1x2y2 boxes; n <= nms_pre (100), so a loop is fine."""
    order = scores.argsort(descending=True)
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        r = order[1:]
        w = (torch.minimum(boxes[i, 2], boxes[r, 2]) - torch.maximum(boxes[i, 0], boxes[r, 0])).clamp(min=0)
        h = (torch.minimum(boxes[i, 3], boxes[r, 3]) - torch.maximum(boxes[i, 1], boxes[r, 1])).clamp(min=0)
        iou = w * h / (area[i] + area[r] - w * h + 1e-8)
        order = r[iou <= thr]
    return torch.stack(keep)


def batched_nms_aabb(boxes: torch.Tensor, scores: torch.Tensor, cls: torch.Tensor, thr: float) -> torch.Tensor:
    """Class-aware NMS (torchvision when installed, else the per-class greedy loop)."""
    try:
        from torchvision.ops import batched_nms
        return batched_nms(boxes.float(), scores.float(), cls, thr)
    except ImportError:
        keep = []
        for c in cls.unique():
            sel = (cls == c).nonzero().squeeze(1)
            keep.append(sel[nms_aabb(boxes[sel], scores[sel], thr)])
        k = torch.cat(keep)
        return k[scores[k].argsort(descending=True)]


class FocalLoss(nn.Module):
    """Loss of the original (focal cls + smooth-L1 reg + direction CE)."""

    def __init__(self, alpha=0.25, gamma=2.0, beta=1 / 9, cls_w=1.0, reg_w=2.0, dir_w=0.2):
        super().__init__()
        self.alpha, self.gamma, self.cls_w, self.reg_w, self.dir_w = alpha, gamma, cls_w, reg_w, dir_w
        self.sl1 = nn.SmoothL1Loss(reduction="none", beta=beta)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, cls_pred, reg_pred, dir_pred, labels, num_pos, reg_t, dir_t):
        n_c = cls_pred.size(1)
        oh = F.one_hot(labels, n_c + 1)[:, :n_c].float()
        p = torch.sigmoid(cls_pred)
        w = self.alpha * (1 - p).pow(self.gamma) * oh + (1 - self.alpha) * p.pow(self.gamma) * (1 - oh)
        cls_loss = (F.binary_cross_entropy(p, oh, reduction="none") * w).sum() / max(1, num_pos)
        reg_loss = self.sl1(reg_pred, reg_t).sum() / max(1, reg_t.size(0))
        dir_loss = self.ce(dir_pred, dir_t) if len(dir_t) else cls_pred.sum() * 0.0
        total = self.cls_w * cls_loss + self.reg_w * reg_loss + self.dir_w * dir_loss
        return dict(cls_loss=cls_loss, reg_loss=reg_loss, dir_cls_loss=dir_loss, total_loss=total)


# ----------------------------------------------------------------------------- the model

class PointPillars(nn.Module):
    def __init__(self, nclasses=3, voxel_size=VOXEL, point_cloud_range=PC_RANGE, max_num_points=32,
                 max_voxels=(16000, 40000)):
        super().__init__()
        self.nclasses, self.vs, self.rng = nclasses, voxel_size, point_cloud_range
        self.max_num_points, self.max_voxels = max_num_points, max_voxels
        self.pillar_encoder = PillarEncoder(voxel_size, point_cloud_range, 9, 64)
        self.backbone = Backbone(64, [64, 128, 256], [3, 5, 5])
        self.neck = Neck([64, 128, 256], [1, 2, 4], [128, 128, 128])
        self.head = Head(384, 2 * nclasses, nclasses)
        self.anchors_generator = Anchors(
            [[0, -39.68, -0.6, 69.12, 39.68, -0.6], [0, -39.68, -0.6, 69.12, 39.68, -0.6],
             [0, -39.68, -1.78, 69.12, 39.68, -1.78]],
            [[0.6, 0.8, 1.73], [0.6, 1.76, 1.73], [1.6, 3.9, 1.56]], [0, 1.57])
        self.assigners = [dict(pos_iou_thr=0.5, neg_iou_thr=0.35, min_iou_thr=0.35),
                          dict(pos_iou_thr=0.5, neg_iou_thr=0.35, min_iou_thr=0.35),
                          dict(pos_iou_thr=0.6, neg_iou_thr=0.45, min_iou_thr=0.45)]
        self.nms_pre, self.nms_thr, self.score_thr, self.max_num = 100, 0.01, 0.1, 50
        self._anchor_cache = None
        self.cls_thr = None          # optional per-class score thresholds (tensor of nclasses), e.g. lower for pedestrians

    def _pillars(self, batched_pts):
        P, C, N = [], [], []
        for i, pts in enumerate(batched_pts):
            v, c, n = voxelize(pts, self.vs, self.rng, self.max_num_points,
                               self.max_voxels[1] if not self.training else self.max_voxels[0])
            P.append(v)
            C.append(F.pad(c, (1, 0), value=i))
            N.append(n)
        return torch.cat(P), torch.cat(C), torch.cat(N)

    def _anchors(self, fm, device):
        key = (tuple(fm), str(device))
        if self._anchor_cache is None or self._anchor_cache[0] != key:
            self._anchor_cache = (key, self.anchors_generator.get_multi_anchors(torch.tensor(fm, device=device)))
        return self._anchor_cache[1]

    def decode(self, cls_pred, reg_pred, dir_pred, anchors):
        """One sample: (A*3,H,W), (A*7,H,W), (A*2,H,W) -> dict(lidar_bboxes (k,7), labels, scores)."""
        cls_pred = torch.sigmoid(cls_pred.permute(1, 2, 0).reshape(-1, self.nclasses))
        reg_pred = reg_pred.permute(1, 2, 0).reshape(-1, 7)
        dir_pred = torch.max(dir_pred.permute(1, 2, 0).reshape(-1, 2), dim=1)[1]
        anchors = anchors.reshape(-1, 7)
        inds = cls_pred.max(1)[0].topk(self.nms_pre)[1]
        cls_pred, reg_pred, dir_pred, anchors = cls_pred[inds], reg_pred[inds], dir_pred[inds], anchors[inds]
        boxes = anchors2bboxes(anchors, reg_pred)
        aabb = nearest_bev(boxes)
        # one class-aware NMS over all (anchor, class) candidates above the score threshold
        sc, cl = cls_pred.reshape(-1), torch.arange(self.nclasses, device=cls_pred.device).repeat(len(cls_pred))
        idx = torch.arange(len(cls_pred), device=cls_pred.device).repeat_interleave(self.nclasses)
        thr = self.score_thr if self.cls_thr is None else self.cls_thr.to(sc.device)[cl]
        m = sc > thr
        sc, cl, idx = sc[m], cl[m], idx[m]
        if len(sc) == 0:
            return dict(lidar_bboxes=np.zeros((0, 7), np.float32), labels=np.zeros(0, np.int64), scores=np.zeros(0, np.float32))
        keep = batched_nms_aabb(aabb[idx], sc, cl, 0.3)[: self.max_num]
        sc, cl, idx = sc[keep], cl[keep], idx[keep]
        b = boxes[idx].clone()
        b[:, 6] = limit_period(b[:, 6], 1, np.pi) + (1 - dir_pred[idx]) * np.pi
        return dict(lidar_bboxes=b.detach().cpu().numpy(), labels=cl.cpu().numpy(), scores=sc.detach().cpu().numpy())

    def forward(self, batched_pts, mode="test", batched_gt_bboxes=None, batched_gt_labels=None):
        pillars, coors, npts = self._pillars(batched_pts)
        feat = self.pillar_encoder(pillars, coors, npts, len(batched_pts))
        x = self.neck(self.backbone(feat))
        cls_pred, reg_pred, dir_pred = self.head(x)
        anchors = self._anchors(cls_pred.shape[-2:], cls_pred.device)
        if mode == "train":
            tgt = anchor_target([anchors] * len(batched_pts), batched_gt_bboxes, batched_gt_labels,
                                self.assigners, self.nclasses)
            return cls_pred, reg_pred, dir_pred, tgt
        return [self.decode(cls_pred[i], reg_pred[i], dir_pred[i], anchors) for i in range(len(batched_pts))]


# ----------------------------------------------------------------------------- CARLA adapter

def carla_to_kitti_pts(scan: np.ndarray) -> np.ndarray:
    p = np.asarray(scan, np.float32)
    if p.ndim != 2 or p.shape[1] < 3:
        raise ValueError(f"expected (N, >=3) scan, got {p.shape}")
    out = np.zeros((len(p), 4), np.float32)
    if len(p) == 0:
        return out
    out[:, 0] = p[:, 0]
    out[:, 1] = -p[:, 1]
    out[:, 2] = p[:, 2] + GROUND_SHIFT
    if p.shape[1] > 3:
        out[:, 3] = np.clip(p[:, 3], 0.0, 1.0)
    return out


def carla_boxes_to_kitti(boxes: np.ndarray) -> np.ndarray:
    """CARLA label rows (x, y, z_center, dx, dy, dz, yaw) in the sensor frame -> KITTI (x, y, z_bottom, w, l, h, yaw)."""
    b = np.asarray(boxes, np.float32)
    out = np.zeros((len(b), 7), np.float32)
    out[:, 0], out[:, 1] = b[:, 0], -b[:, 1]
    out[:, 2] = b[:, 2] - b[:, 5] / 2 + GROUND_SHIFT
    out[:, 3], out[:, 4], out[:, 5] = b[:, 4], b[:, 3], b[:, 5]       # w along y, l along x
    out[:, 6] = -b[:, 6]
    return out


def kitti_boxes_to_carla(b: np.ndarray) -> np.ndarray:
    out = np.zeros((len(b), 7), np.float32)
    out[:, 0], out[:, 1] = b[:, 0], -b[:, 1]
    out[:, 5] = b[:, 5]
    out[:, 2] = b[:, 2] + b[:, 5] / 2 - GROUND_SHIFT
    out[:, 3], out[:, 4] = b[:, 4], b[:, 3]
    out[:, 6] = -b[:, 6]
    return out


def _rot_xy(a: np.ndarray, th: float) -> np.ndarray:
    c, s_ = np.cos(th), np.sin(th)
    out = a.copy()
    out[:, 0] = c * a[:, 0] - s_ * a[:, 1]
    out[:, 1] = s_ * a[:, 0] + c * a[:, 1]
    return out


class PointPillarsDetector:
    """Inference wrapper: CARLA scan -> detections (x, y, z, l, w, h, yaw, score, cls) in the sensor frame.

    surround=True runs the front-view network on the scan rotated by 0/90/180/270 degrees in one batch and keeps
    the +-SECTOR_DEG sector in front of each copy (360 degree coverage: adjacent lanes, rear)."""
    SECTOR_DEG = 50.0

    def __init__(self, weights: str, device: str = "cuda", score_thr: float = 0.3, fp16: bool = True,
                 nclasses: int = 3, surround: bool = False) -> None:
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        if self.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        self.net = PointPillars(nclasses=nclasses).to(self.dev).eval()
        sd = torch.load(weights, map_location=self.dev, weights_only=True)
        self.net.load_state_dict(sd["model"] if "model" in sd else sd)
        self.fp16 = fp16 and self.dev.type == "cuda"
        self.net.score_thr = score_thr
        self.net.cls_thr = torch.tensor([min(score_thr, 0.15), score_thr, score_thr])   # pedestrians are weaker
        self.surround = surround

    @torch.no_grad()
    def __call__(self, scan: np.ndarray) -> np.ndarray:
        angles = (0.0, 0.5 * np.pi, -0.5 * np.pi, np.pi) if self.surround else (0.0,)
        batch = []
        for th in angles:
            p = np.asarray(scan, np.float32).copy()
            p[:, :2] = _rot_xy(p[:, :2], th)
            batch.append(torch.from_numpy(carla_to_kitti_pts(p)).to(self.dev))
        with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.fp16):
            res = self.net(batch, mode="test")
        rows = []
        for th, r in zip(angles, res):
            if len(r["lidar_bboxes"]) == 0:
                continue
            b = kitti_boxes_to_carla(r["lidar_bboxes"].astype(np.float32))
            if self.surround:
                az = np.degrees(np.arctan2(b[:, 1], b[:, 0]))
                keep = np.abs(az) < self.SECTOR_DEG
                b, sc, lb = b[keep], r["scores"][keep], r["labels"][keep]
            else:
                sc, lb = r["scores"], r["labels"]
            if len(b) == 0:
                continue
            b = b.copy()
            b[:, :2] = _rot_xy(b[:, :2], -th)
            b[:, 6] = b[:, 6] - th
            rows.append(np.column_stack([b, sc, lb]))
        if not rows:
            return np.zeros((0, 9), np.float32)
        out = np.concatenate(rows).astype(np.float32)
        if self.surround and len(out) > 1:                    # overlapping sector borders: drop duplicates
            order = np.argsort(-out[:, 7])
            keep = []
            for i in order:
                if all(np.hypot(*(out[i, :2] - out[j, :2])) > 1.5 for j in keep):
                    keep.append(i)
            out = out[keep]
        return out


def load_pretrained_kitti(path: str, dev="cpu") -> PointPillars:
    net = PointPillars().to(dev)
    net.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    return net


__all__ = ["PointPillars", "PointPillarsDetector", "FocalLoss", "voxelize", "carla_boxes_to_kitti",
           "kitti_boxes_to_carla", "carla_to_kitti_pts"]
