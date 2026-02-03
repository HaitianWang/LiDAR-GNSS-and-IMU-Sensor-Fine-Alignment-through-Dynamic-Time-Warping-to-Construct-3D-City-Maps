#!/usr/bin/env python3
import os, argparse, time
from pathlib import Path
import numpy as np

# KISS-ICP
from kiss_icp.datasets import dataset_factory
from kiss_icp.pipeline import OdometryPipeline

# Ouster SDK
from ouster import sdk as osdk


# ---------------------- 基础 IO ----------------------

def write_tum(poses, stamps, out_path):
    out = []
    for T, ts in zip(poses, stamps):
        R = T[:3, :3]
        t = T[:3, 3]
        tr = R[0,0] + R[1,1] + R[2,2]
        if tr > 0:
            qw = np.sqrt(1.0 + tr) / 2.0
            qx = (R[2,1] - R[1,2]) / (4.0 * qw + 1e-12)
            qy = (R[0,2] - R[2,0]) / (4.0 * qw + 1e-12)
            qz = (R[1,0] - R[0,1]) / (4.0 * qw + 1e-12)
        else:
            qw = np.sqrt(max(0.0, 1 + tr)) / 2.0
            qx = (R[2,1] - R[1,2]) / (4.0 * qw + 1e-12)
            qy = (R[0,2] - R[2,0]) / (4.0 * qw + 1e-12)
            qz = (R[1,0] - R[0,1]) / (4.0 * qw + 1e-12)
        out.append([ts, t[0], t[1], t[2], qx, qy, qz, qw])
    np.savetxt(out_path, np.array(out), fmt="%.9f")


def voxel_downsample(points, voxel=0.2):
    if points.size == 0:
        return points
    vox = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(vox, axis=0, return_index=True)
    return points[idx]


def voxel_downsample_rgb(points, colors, voxel=0.2):
    if points.size == 0:
        return points, colors
    vox = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(vox, axis=0, return_index=True)
    return points[idx], colors[idx]


def save_ply_rgb(points, colors, ply_path):
    """储存带 RGB 颜色的 ASCII PLY（colors 为 0-255 uint8）"""
    points = points.astype(np.float32)
    colors = colors.astype(np.uint8)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with open(ply_path, "w") as f:
        f.write(header)
        for (x, y, z), (r, g, b) in zip(points, colors):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


# ---------------------- 颜色与分块 ----------------------

TABLEAU10 = np.array([
    [ 31,119,180],[255,127, 14],[ 44,160, 44],[214, 39, 40],[148,103,189],
    [140, 86, 75],[227,119,194],[127,127,127],[188,189, 34],[ 23,190,207]
], dtype=np.uint8)

RED   = np.array([255,  0,  0], dtype=np.uint8)
GREY  = np.array([128,128,128], dtype=np.uint8)

def chunk_color(chunk_id):
    return TABLEAU10[chunk_id % len(TABLEAU10)]


# ---------------------- RANSAC 拟合地面 ----------------------

def ransac_plane(P, max_iters=300, dist_thresh=0.05, stop_inliers_ratio=0.55, seed=0):
    """RANSAC 平面拟合，返回 (n, d, inlier_mask)，n·x + d = 0；n 朝 +Z"""
    if len(P) < 3:
        return np.array([0,0,1.], float), 0.0, np.ones(len(P), bool)
    rng = np.random.default_rng(seed)
    N = len(P)
    best_cnt, best_n, best_d, best_mask = -1, None, None, None
    for _ in range(max_iters):
        idx = rng.choice(N, 3, replace=False)
        a, b, c = P[idx]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        d = -float(n @ a)
        s = P @ n + d
        mask = np.abs(s) < dist_thresh
        cnt = int(mask.sum())
        if cnt > best_cnt:
            best_cnt, best_n, best_d, best_mask = cnt, n, d, mask
            if cnt / N >= stop_inliers_ratio:
                break
    # 用内点做一次 SVD 微调
    if best_mask is not None and best_mask.any():
        Q = P[best_mask]
        c = Q.mean(axis=0)
        _, _, Vt = np.linalg.svd(Q - c, full_matrices=False)
        n = Vt[-1]
        if n[2] < 0:
            n = -n
        d = -float(n @ c)
        s = P @ n + d
        mask = np.abs(s) < dist_thresh
        return n.astype(float), d, mask
    # 兜底：直接按最低方差方向
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[-1]
    if n[2] < 0: n = -n
    d = -float(n @ c)
    s = P @ n + d
    mask = np.abs(s) < dist_thresh
    return n.astype(float), d, mask


def build_ground_plane(src, poses, xyz_lut,
                       frames=80, range_max=50.0,
                       pre_voxel=0.30, keep_low_ratio=0.3,
                       ransac_thresh=0.06, seed=0):
    """用前 frames 帧估计地面，返回 (n,d)。"""
    pts_buf = []
    use_N = min(frames, poses.shape[0])
    for i in range(use_N):
        scan = src[i]
        if isinstance(scan, (list, tuple)):
            scan = scan[0]
        xyz = xyz_lut(scan).reshape(-1, 3)
        dist = np.linalg.norm(xyz, axis=1)
        mask = np.isfinite(dist) & (dist > 0) & (dist <= range_max)
        p = xyz[mask]
        if p.size == 0:
            continue
        p = voxel_downsample(p, voxel=pre_voxel)
        T = poses[i]; R, t = T[:3,:3], T[:3,3]
        p = (p @ R.T) + t
        k = max(1000, int(keep_low_ratio * len(p)))
        p = p[np.argpartition(p[:,2], k)[:k]]
        pts_buf.append(p)

    if not pts_buf:
        print("[Ground] No points collected, fallback to Z+ as up.")
        return np.array([0,0,1.], float), 0.0

    P = np.vstack(pts_buf)
    # 随机子采样以加速 RANSAC（上限 200k）
    if len(P) > 200_000:
        idx = np.random.default_rng(seed).choice(len(P), 200_000, replace=False)
        P = P[idx]
    n, d, _ = ransac_plane(P, max_iters=400, dist_thresh=ransac_thresh,
                           stop_inliers_ratio=0.6, seed=seed)
    print(f"[Ground] plane: n={n}, d={d:.3f}")
    return n, d


# ---------------------- 主流程 ----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True, help="Path to Ouster .pcap")
    ap.add_argument("--meta", required=True, help="Path to Ouster metadata .json")
    ap.add_argument("--out",  required=True, help="Output directory")
    ap.add_argument("--n_scans", type=int, default=-1, help="Number of scans to process (-1 = all)")
    ap.add_argument("--max_range", type=float, default=100.0)
    ap.add_argument("--voxel", type=float, default=0.20, help="Per-frame voxel size (m)")
    ap.add_argument("--final_voxel", type=float, default=0.20, help="Final global voxel size (m)")
    ap.add_argument("--max_points", type=int, default=8_000_000, help="Max points in final map")
    # 地面/颜色/分块可视化
    ap.add_argument("--use_ransac_ground", action="store_true", help="Estimate ground via RANSAC and colorize")
    ap.add_argument("--ground_frames", type=int, default=80, help="Frames to estimate the ground")
    ap.add_argument("--ground_margin", type=float, default=0.05, help="Below-plane distance (m) to mark as underground")
    ap.add_argument("--ground_band", type=float, default=0.04, help="|distance|<=band is considered on-ground")
    ap.add_argument("--chunk_size", type=int, default=100, help="Export colored PLY every <chunk_size> frames")
    args = ap.parse_args()

    out_dir = Path(args.out)
    (out_dir / "chunks").mkdir(parents=True, exist_ok=True)

    # 1) KISS-ICP 里程计
    dataset = dataset_factory(
        dataloader="ouster",
        data_dir=Path(args.pcap),
        meta=Path(args.meta)
    )
    pipe = OdometryPipeline(
        dataset=dataset,
        visualize=False,
        n_scans=args.n_scans,
        jump=0,
        max_range=args.max_range
    )
    t0 = time.time()
    pipe.run()
    print(f"[KISS-ICP] finished in {time.time()-t0:.1f}s")

    poses = pipe.poses
    N = poses.shape[0]

    # 2) Ouster SDK 打开数据源 + XYZ LUT
    src = osdk.open_source(
        args.pcap, meta=[args.meta],
        collate=False, sensor_idx=0, index=True
    )
    info = getattr(src, "sensor_info", None)
    if info is None:
        info = getattr(src, "metadata", None)
    if isinstance(info, (list, tuple)):
        info = info[0]
    xyz_lut = osdk.core.XYZLut(info)

    # 3) 可选：RANSAC 地面拟合
    ground_n = ground_d = None
    if args.use_ransac_ground:
        print(f"[Ground] Estimating from first {args.ground_frames} frames ...")
        ground_n, ground_d = build_ground_plane(
            src, poses, xyz_lut,
            frames=args.ground_frames,
            range_max=min(args.max_range, 50.0),
            pre_voxel=max(0.25, args.voxel),
            keep_low_ratio=0.3,
            ransac_thresh=max(0.04, args.ground_band * 1.2),
            seed=0
        )

    # 4) 拼合 + 颜色标注 + 分块导出
    all_pts, all_rgb = [], []
    ts_list = []
    kept, chunk_id = 0, 0
    chunk_pts, chunk_rgb = [], []

    for i in range(N):
        scan = src[i]
        if isinstance(scan, (list, tuple)):
            scan = scan[0]

        ts_arr = getattr(scan, "timestamp", None)
        ts = float(ts_arr[0]) * 1e-9 if ts_arr is not None else float(i)
        ts_list.append(ts)

        xyz = xyz_lut(scan).reshape(-1, 3)
        dist = np.linalg.norm(xyz, axis=1)
        mask = np.isfinite(dist) & (dist > 0) & (dist <= args.max_range)
        pts = xyz[mask]
        if pts.size == 0:
            continue

        pts = voxel_downsample(pts, voxel=args.voxel)

        T = poses[i]; R, t = T[:3,:3], T[:3,3]
        pts = (pts @ R.T) + t

        # 颜色：优先地面/地下，其余按分块颜色
        if args.use_ransac_ground and ground_n is not None:
            s = pts @ ground_n + ground_d
            below = s < -args.ground_margin
            on_g  = np.abs(s) <= args.ground_band
            other = ~(below | on_g)

            colors = np.empty((len(pts), 3), dtype=np.uint8)
            if below.any(): colors[below] = RED
            if on_g.any():  colors[on_g]  = GREY
            if other.any(): colors[other] = chunk_color(chunk_id)
        else:
            colors = np.tile(chunk_color(chunk_id), (len(pts), 1))

        chunk_pts.append(pts)
        chunk_rgb.append(colors)

        kept += len(pts)
        # 分块导出
        if (i + 1) % args.chunk_size == 0 or i == N - 1:
            Cpts = np.vstack(chunk_pts)
            Crgb = np.vstack(chunk_rgb)
            # 分块内再轻度体素，防止太大
            Cpts, Crgb = voxel_downsample_rgb(Cpts, Crgb, voxel=max(args.voxel, 0.15))
            save_ply_rgb(Cpts, Crgb, out_dir / "chunks" / f"chunk_{i+1-args.chunk_size+1:04d}_{i+1:04d}.ply")
            chunk_id += 1
            chunk_pts, chunk_rgb = [], []

        # 全局累计（为总图）
        all_pts.append(pts)
        all_rgb.append(colors)

        if kept >= args.max_points:
            print(f"[WARN] reached max_points={args.max_points}, early stop at frame {i+1}/{N}")
            break

    if all_pts:
        all_pts = np.vstack(all_pts)
        all_rgb = np.vstack(all_rgb)
        # 全局体素（保持颜色一致性：取体素第一个点的颜色）
        all_pts, all_rgb = voxel_downsample_rgb(all_pts, all_rgb, voxel=args.final_voxel)
        save_ply_rgb(all_pts, all_rgb, out_dir / "map_colored.ply")
    else:
        all_pts = np.empty((0,3), np.float32)
        all_rgb = np.empty((0,3), np.uint8)

    # 5) 输出位姿
    np.save(out_dir / "trajectory.npy", poses)
    write_tum(poses[:len(ts_list)], ts_list, out_dir / "poses_tum.txt")

    print(f"[DONE] poses: {out_dir/'poses_tum.txt'}")
    if len(all_pts):
        print(f"[DONE] colored map: {out_dir/'map_colored.ply'}  (points={len(all_pts)})")
    print(f"[DONE] chunks: {out_dir/'chunks'} (every {args.chunk_size} frames)")


if __name__ == "__main__":
    main()
