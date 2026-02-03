#!/usr/bin/env python3
import os, argparse, time
from pathlib import Path
import numpy as np
from tqdm import tqdm

# KISS-ICP
from kiss_icp.datasets import dataset_factory
from kiss_icp.pipeline import OdometryPipeline

# Ouster SDK
from ouster import sdk as osdk

# ---------- IO ----------
def write_tum(poses, stamps, out_path):
    out = []
    for T, ts in zip(poses, stamps):
        R = T[:3, :3]; t = T[:3, 3]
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
    if points.size == 0: return points
    vox = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(vox, axis=0, return_index=True)
    return points[idx]

def voxel_downsample_rgb(points, colors, voxel=0.2):
    if points.size == 0: return points, colors
    vox = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(vox, axis=0, return_index=True)
    return points[idx], colors[idx]

def save_ply_rgb(points, colors, ply_path):
    points = points.astype(np.float32)
    colors = colors.astype(np.uint8)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(ply_path, "w") as f:
        f.write(header)
        for (x, y, z), (r, g, b) in zip(points, colors):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")

# ---------- 颜色 ----------
TABLEAU10 = np.array([
    [ 31,119,180],[255,127, 14],[ 44,160, 44],[214, 39, 40],[148,103,189],
    [140, 86, 75],[227,119,194],[127,127,127],[188,189, 34],[ 23,190,207]
], dtype=np.uint8)
RED  = np.array([255, 0, 0], dtype=np.uint8)
GREY = np.array([128,128,128], dtype=np.uint8)
BLACK = np.array([0,0,0], dtype=np.uint8)
def chunk_color(cid): return TABLEAU10[cid % len(TABLEAU10)]

# ---------- RANSAC 拟合地面 ----------
def ransac_plane(P, max_iters=300, dist_thresh=0.06, stop_inliers_ratio=0.6, seed=0):
    if len(P) < 3:
        return np.array([0,0,1.], float), 0.0, np.ones(len(P), bool)
    rng = np.random.default_rng(seed)
    N = len(P)
    best = (-1, None, None, None)
    for _ in range(max_iters):
        a,b,c = P[rng.choice(N, 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n = n / nn; d = -float(n @ a)
        s = P @ n + d
        mask = np.abs(s) < dist_thresh
        cnt = int(mask.sum())
        if cnt > best[0]:
            best = (cnt, n, d, mask)
            if cnt / N >= stop_inliers_ratio: break
    cnt, n, d, mask = best
    if mask is not None and mask.any():
        Q = P[mask]; c = Q.mean(axis=0)
        _, _, Vt = np.linalg.svd(Q - c, full_matrices=False)
        n = Vt[-1];  n = n if n[2] >= 0 else -n
        d = -float(n @ c); s = P @ n + d; mask = np.abs(s) < dist_thresh
        return n.astype(float), d, mask
    c = P.mean(axis=0); _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[-1]; n = n if n[2] >= 0 else -n
    d = -float(n @ c); s = P @ n + d; mask = np.abs(s) < dist_thresh
    return n.astype(float), d, mask

def build_ground_plane(src, poses, xyz_lut,
                       frames=120, range_max=50.0,
                       pre_voxel=0.30, keep_low_ratio=0.3,
                       ransac_thresh=0.08, seed=0):
    pts_buf = []
    use_N = min(frames, poses.shape[0])
    for i in tqdm(range(use_N), desc="Building ground plane", unit="frame"):
        scan = src[i]
        if isinstance(scan, (list, tuple)): scan = scan[0]
        xyz = xyz_lut(scan).reshape(-1, 3)
        dist = np.linalg.norm(xyz, axis=1)
        m = np.isfinite(dist) & (dist > 0) & (dist <= range_max)
        p = xyz[m]
        if p.size == 0: continue
        p = voxel_downsample(p, voxel=pre_voxel)
        T = poses[i]; R, t = T[:3,:3], T[:3,3]
        p = (p @ R.T) + t
        k = max(1000, int(keep_low_ratio * len(p)))
        p = p[np.argpartition(p[:,2], k)[:k]]
        pts_buf.append(p)
    if not pts_buf:
        print("[Ground] No points found; defaulting to Z+.")
        return np.array([0,0,1.], float), 0.0
    P = np.vstack(pts_buf)
    if len(P) > 200_000:
        P = P[np.random.default_rng(seed).choice(len(P), 200_000, replace=False)]
    n, d, _ = ransac_plane(P, max_iters=400, dist_thresh=ransac_thresh,
                           stop_inliers_ratio=0.6, seed=seed)
    print(f"[Ground] plane: n={n}, d={d:.3f}  (thresh={ransac_thresh})")
    return n, d

# ---------- 主流程 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out",  required=True)
    ap.add_argument("--n_scans", type=int, default=-1)
    ap.add_argument("--max_range", type=float, default=100.0)
    ap.add_argument("--voxel", type=float, default=0.20, help="Per-frame voxel")
    ap.add_argument("--final_voxel", type=float, default=0.20, help="Global voxel")
    # 地面拟合与厚度控制（非对称带）
    ap.add_argument("--use_ransac_ground", action="store_true")
    ap.add_argument("--ground_frames", type=int, default=120)
    ap.add_argument("--ground_below", type=float, default=0.05,
                    help="地下阈值：s < -ground_below 判为红色")
    ap.add_argument("--ground_above", type=float, default=0.12,
                    help="地面厚度上限：-ground_below <= s <= +ground_above 判为灰色")
    ap.add_argument("--ground_ransac_thresh", type=float, default=None,
                    help="RANSAC 内点阈值（不设则随 ground_above 自动给个合理值）")
    # 上色颗粒度（只用于上色、不再导出 chunk 文件）
    ap.add_argument("--chunk_size", type=int, default=100,
                    help="每多少帧切换一种分块颜色（仅用于可视化上色）")
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # 1) KISS-ICP 里程计
    dataset = dataset_factory(dataloader="ouster",
                              data_dir=Path(args.pcap),
                              meta=Path(args.meta))
    pipe = OdometryPipeline(dataset=dataset, visualize=False,
                            n_scans=args.n_scans, jump=0, max_range=args.max_range)
    t0 = time.time(); pipe.run()
    print(f"[KISS-ICP] finished in {time.time()-t0:.1f}s")
    poses = pipe.poses; N = poses.shape[0]

    # 2) 打开源 + LUT
    src = osdk.open_source(args.pcap, meta=[args.meta], collate=False, sensor_idx=0, index=True)
    info = getattr(src, "sensor_info", None) or getattr(src, "metadata", None)
    if isinstance(info, (list, tuple)): info = info[0]
    xyz_lut = osdk.core.XYZLut(info)

    # 3) 地面拟合
    ground_n = ground_d = None
    if args.use_ransac_ground:
        rth = args.ground_ransac_thresh
        if rth is None:
            rth = max(0.05, args.ground_above * 0.8)  # 上方厚度越厚，RANSAC 阈值适当放宽
        ground_n, ground_d = build_ground_plane(
            src, poses, xyz_lut,
            frames=args.ground_frames,
            range_max=min(args.max_range, 50.0),
            pre_voxel=max(0.25, args.voxel),
            keep_low_ratio=0.3,
            ransac_thresh=rth,
            seed=0
        )

    # 4) 融合 & 上色（仅保留两份最终结果）
    all_pts, all_rgb, all_is_red = [], [], []
    ts_list = []
    kept, chunk_id = 0, 0

    for i in tqdm(range(N), desc="Processing scans", unit="frame", 
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'):
        scan = src[i]
        if isinstance(scan, (list, tuple)): scan = scan[0]
        ts_arr = getattr(scan, "timestamp", None)
        ts = float(ts_arr[0]) * 1e-9 if ts_arr is not None else float(i)
        ts_list.append(ts)

        xyz = xyz_lut(scan).reshape(-1, 3)
        dist = np.linalg.norm(xyz, axis=1)
        m = np.isfinite(dist) & (dist > 0) & (dist <= args.max_range)
        pts = xyz[m]
        if pts.size == 0: 
            if (i+1) % args.chunk_size == 0: chunk_id += 1
            continue

        pts = voxel_downsample(pts, voxel=args.voxel)
        T = poses[i]; R, t = T[:3,:3], T[:3,3]
        pts = (pts @ R.T) + t

        # 上色规则（非对称厚度带）
        if args.use_ransac_ground and ground_n is not None:
            s = pts @ ground_n + ground_d
            below = s < -args.ground_below
            on_g  = (~below) & (s <=  args.ground_above)
            other = ~(below | on_g)
            colors = np.empty((len(pts),3), np.uint8)
            if below.any(): colors[below] = RED
            if on_g.any():  colors[on_g]  = GREY
            if other.any(): colors[other] = BLACK
            is_red = below
        else:
            colors = np.tile(chunk_color(chunk_id), (len(pts),1))
            is_red = np.zeros(len(pts), dtype=bool)

        all_pts.append(pts); all_rgb.append(colors); all_is_red.append(is_red)

        kept += len(pts)
        if (i+1) % args.chunk_size == 0: chunk_id += 1

    if all_pts:
        print(f"[INFO] Aggregating {len(all_pts)} point clouds...")
        all_pts  = np.vstack(all_pts)
        all_rgb  = np.vstack(all_rgb)
        all_is_red = np.concatenate(all_is_red)
        
        print(f"[INFO] Voxel downsampling {len(all_pts)} points...")
        # 全局体素（颜色随第一个点）
        all_pts, all_rgb = voxel_downsample_rgb(all_pts, all_rgb, voxel=args.final_voxel)
        print(f"[INFO] Downsampled to {len(all_pts)} points")

        # (A) 完整着色图（含红色地下 & 灰色地面 & chunk 颜色）
        print("[INFO] Saving full colored map...")
        save_ply_rgb(all_pts, all_rgb, out_dir / "map_full_colored.ply")

        # (B) 去除地下点后的着色图（把红色点去掉再存）
        # 由于体素下采样后已失去逐点 is_red 映射，这里简单再依据"红色"过滤：
        print("[INFO] Filtering underground points...")
        not_red = ~( (all_rgb[:,0]==255) & (all_rgb[:,1]==0) & (all_rgb[:,2]==0) )
        print(f"[INFO] Saving map without underground ({np.sum(not_red)} points)...")
        save_ply_rgb(all_pts[not_red], all_rgb[not_red], out_dir / "map_no_underground.ply")
    else:
        print("[WARN] No points aggregated; outputs skipped.")

    # 5) 轨迹
    np.save(out_dir / "trajectory.npy", poses)
    write_tum(poses[:len(ts_list)], ts_list, out_dir / "poses_tum.txt")
    print(f"[DONE] poses: {out_dir/'poses_tum.txt'}")
    print(f"[DONE] full colored: {out_dir/'map_full_colored.ply'}")
    print(f"[DONE] no underground: {out_dir/'map_no_underground.ply'}")

if __name__ == "__main__":
    main()
