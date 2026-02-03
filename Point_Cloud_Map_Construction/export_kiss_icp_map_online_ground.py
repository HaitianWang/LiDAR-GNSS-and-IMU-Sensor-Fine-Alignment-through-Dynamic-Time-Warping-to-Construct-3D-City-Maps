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

# ---------- 颜色 ----------
TABLEAU10 = np.array([
    [ 31,119,180],[255,127, 14],[ 44,160, 44],[214, 39, 40],[148,103,189],
    [140, 86, 75],[227,119,194],[127,127,127],[188,189, 34],[ 23,190,207]
], dtype=np.uint8)
RED   = np.array([255, 0, 0], dtype=np.uint8)
GREY  = np.array([128,128,128], dtype=np.uint8)
BLACK = np.array([0,0,0], dtype=np.uint8)

def chunk_color(cid):
    return TABLEAU10[cid % len(TABLEAU10)]

# ---------- IO ----------
def write_tum(poses, stamps, out_path):
    out = []
    for T, ts in zip(poses, stamps):
        R = T[:3, :3]; t = T[:3, 3]
        tr = float(R[0,0] + R[1,1] + R[2,2])
        if tr > 0:
            qw = np.sqrt(1.0 + tr) / 2.0
            qx = (R[2,1] - R[1,2]) / (4.0 * qw + 1e-12)
            qy = (R[0,2] - R[2,0]) / (4.0 * qw + 1e-12)
            qz = (R[1,0] - R[0,1]) / (4.0 * qw + 1e-12)
        else:
            qw = np.sqrt(max(0.0, 1.0 + tr)) / 2.0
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

# ---------- RANSAC 平面 ----------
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

# ---------- 在线更新地面（与原来一致） ----------
def update_plane_online(
    pts_world,
    prev_n, prev_d,
    band=0.25, low_ratio=0.25,
    voxel=0.30, ransac_thresh=0.08, iters=120,
    ema=0.85, seed=0, min_cand=600, min_inliers=300
):
    if pts_world.size == 0:
        return prev_n, prev_d

    if prev_n is None or prev_d is None:
        k = max(min_cand, int(low_ratio * len(pts_world)))
        idx = np.argpartition(pts_world[:, 2], k)[:k]
        cand = voxel_downsample(pts_world[idx], voxel=voxel)
        if len(cand) < 3:
            return prev_n, prev_d
        n_new, d_new, mask = ransac_plane(
            cand, max_iters=iters, dist_thresh=ransac_thresh,
            stop_inliers_ratio=0.65, seed=seed
        )
        if mask.sum() < min_inliers or n_new[2] < 0.5:
            return prev_n, prev_d
        n_new = n_new if n_new[2] >= 0 else -n_new
        c = cand[mask].mean(axis=0)
        d_new = -float(n_new @ c)
        return n_new, d_new

    s_prev = pts_world @ prev_n + prev_d
    cand = pts_world[np.abs(s_prev) < band]
    if len(cand) < min_cand:
        k = max(min_cand, int(low_ratio * len(pts_world)))
        idx = np.argpartition(pts_world[:, 2], k)[:k]
        cand = np.vstack([cand, pts_world[idx]])
    cand = voxel_downsample(cand, voxel=voxel)
    if len(cand) < 3:
        return prev_n, prev_d

    n_fit, d_fit, mask = ransac_plane(
        cand, max_iters=iters, dist_thresh=ransac_thresh,
        stop_inliers_ratio=0.65, seed=seed
    )
    if mask.sum() < min_inliers:
        return prev_n, prev_d

    n_fit = n_fit if n_fit[2] >= 0 else -n_fit
    c = cand[mask].mean(axis=0)
    d_fit = -float(n_fit @ c)

    n_blend = ema * prev_n + (1.0 - ema) * n_fit
    n_blend /= (np.linalg.norm(n_blend) + 1e-12)
    d_blend = -float(n_blend @ c)
    return n_blend, d_blend

# ---------- 主流程（改成 start/end 范围） ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out",  required=True)

    # 替换原来的 --n_scans：
    # start/end 为**帧索引**（0-based）；end=-1 表示到最后一帧；start=-1 表示从 0 开始
    ap.add_argument("--start_scan", type=int, default=-1,
                    help="起始帧索引(含)，-1 表示从 0 开始")
    ap.add_argument("--end_scan", type=int, default=-1,
                    help="结束帧索引(含)，-1 表示到最后一帧")

    ap.add_argument("--max_range", type=float, default=100.0)
    ap.add_argument("--voxel", type=float, default=0.20, help="Per-frame voxel")
    ap.add_argument("--final_voxel", type=float, default=0.20, help="Global voxel")
    ap.add_argument("--chunk_size", type=int, default=100, help="每多少帧切换一种分块颜色")

    # 在线地面
    ap.add_argument("--use_ransac_ground", action="store_true",
                    help="开启地面检测与上色（红/灰/分块色）")
    ap.add_argument("--ground_online", action="store_true",
                    help="逐帧在线估计地面（自适应城市起伏）")
    ap.add_argument("--ground_candidate_band", type=float, default=0.25)
    ap.add_argument("--ground_low_ratio", type=float, default=0.25)
    ap.add_argument("--ground_ema", type=float, default=0.85)
    ap.add_argument("--ground_ransac_iters", type=int, default=120)
    ap.add_argument("--ground_below", type=float, default=0.06)
    ap.add_argument("--ground_above", type=float, default=0.18)
    ap.add_argument("--ground_ransac_thresh", type=float, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # 1) KISS-ICP 数据集（用于长度与里程计）
    dataset = dataset_factory(
        dataloader="ouster",
        data_dir=Path(args.pcap),
        meta=Path(args.meta)
    )
    total_scans = len(dataset)

    # 解析 start/end（end 为**含**）
    start_idx = 0 if args.start_scan is None or args.start_scan < 0 else int(args.start_scan)
    end_idx = (total_scans - 1) if args.end_scan is None or args.end_scan < 0 else int(args.end_scan)

    # 边界与顺序检查
    start_idx = max(0, min(start_idx, total_scans - 1))
    end_idx   = max(0, min(end_idx,   total_scans - 1))
    if end_idx < start_idx:
        raise ValueError(f"Invalid range: start_scan={start_idx} > end_scan={end_idx}")

    # 供管线使用的数量（含 end，所以 +1）
    n_scans_for_pipeline = end_idx - start_idx + 1

    # 2) 里程计（用 jump=start，n_scans=区间长度）
    pipe = OdometryPipeline(
        dataset=dataset,
        visualize=False,
        n_scans=n_scans_for_pipeline,
        jump=start_idx,
        max_range=args.max_range
    )
    t0 = time.time()
    pipe.run()
    print(f"[KISS-ICP] finished in {time.time()-t0:.1f}s")
    poses = pipe.poses              # 形状: [N, 4, 4]
    N = poses.shape[0]              # 应等于 end_idx - start_idx + 1

    # 3) 打开源 + LUT（用于取原始点）
    src = osdk.open_source(args.pcap, meta=[args.meta], collate=False, sensor_idx=0, index=True)
    info = getattr(src, "sensor_info", None) or getattr(src, "metadata", None)
    if isinstance(info, (list, tuple)): info = info[0]
    xyz_lut = osdk.core.XYZLut(info)

    # 4) 在线地面参数
    ground_n = None
    ground_d = None
    rth = args.ground_ransac_thresh or max(0.05, args.ground_above * 0.8)

    # 5) 融合 & 上色（仅保留两份最终结果）
    all_pts, all_rgb = [], []
    ts_list = []
    chunk_id = 0

    pbar = tqdm(range(N), desc=f"Processing scans [{start_idx}..{end_idx}]", unit="frame",
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
    for i in pbar:
        global_idx = start_idx + i

        scan = src[global_idx]
        if isinstance(scan, (list, tuple)): scan = scan[0]
        ts_arr = getattr(scan, "timestamp", None)
        ts = float(ts_arr[0]) * 1e-9 if ts_arr is not None else float(global_idx)
        ts_list.append(ts)

        xyz = xyz_lut(scan).reshape(-1, 3)
        dist = np.linalg.norm(xyz, axis=1)
        m = np.isfinite(dist) & (dist > 0) & (dist <= args.max_range)
        pts = xyz[m]
        if pts.size == 0:
            if (i+1) % args.chunk_size == 0: chunk_id += 1
            continue

        pts = voxel_downsample(pts, voxel=args.voxel)

        # 变到全局
        T = poses[i]; R, t = T[:3,:3], T[:3,3]
        pts = (pts @ R.T) + t

        # 在线更新地面（可选）
        if args.use_ransac_ground and args.ground_online:
            ground_n, ground_d = update_plane_online(
                pts_world=pts,
                prev_n=ground_n, prev_d=ground_d,
                band=args.ground_candidate_band,
                low_ratio=args.ground_low_ratio,
                voxel=max(0.25, args.voxel),
                ransac_thresh=rth,
                iters=args.ground_ransac_iters,
                ema=args.ground_ema,
                seed=0
            )

        # 上色/分类（红/灰/分块色）
        if args.use_ransac_ground and (ground_n is not None):
            s = pts @ ground_n + ground_d
            below = s < -args.ground_below
            on_g  = (~below) & (s <= args.ground_above)
            other = ~(below | on_g)

            colors = np.empty((len(pts),3), np.uint8)
            if below.any(): colors[below] = RED
            if on_g.any():  colors[on_g]  = GREY
            if other.any(): colors[other] = BLACK
        else:
            colors = np.tile(chunk_color(chunk_id), (len(pts),1))

        all_pts.append(pts)
        all_rgb.append(colors)

        if (i+1) % args.chunk_size == 0:
            chunk_id += 1

    if all_pts:
        print(f"[INFO] Aggregating {len(all_pts)} point clouds...")
        all_pts  = np.vstack(all_pts)
        all_rgb  = np.vstack(all_rgb)

        print(f"[INFO] Voxel downsampling {len(all_pts)} points to final map...")
        all_pts, all_rgb = voxel_downsample_rgb(all_pts, all_rgb, voxel=args.final_voxel)
        print(f"[INFO] Downsampled to {len(all_pts)} points")

        # (A) 含红色地下 + 灰色地面 + 分块色 的完整图
        save_ply_rgb(all_pts, all_rgb, out_dir / "map_full_colored.ply")

        # (B) 去除红色（地下）后的图
        not_red = ~((all_rgb[:,0]==255) & (all_rgb[:,1]==0) & (all_rgb[:,2]==0))
        save_ply_rgb(all_pts[not_red], all_rgb[not_red], out_dir / "map_no_underground.ply")
    else:
        print("[WARN] No points aggregated; outputs skipped.")

    # 6) 轨迹（只写当前区间）
    np.save(out_dir / "trajectory.npy", poses)
    write_tum(poses[:len(ts_list)], ts_list, out_dir / "poses_tum.txt")
    with open(out_dir / "range.txt", "w") as f:
        f.write(f"start_scan={start_idx}\nend_scan={end_idx}\ncount={N}\n")
    print(f"[DONE] range:         {out_dir/'range.txt'}")
    print(f"[DONE] poses:         {out_dir/'poses_tum.txt'}")
    print(f"[DONE] full colored:  {out_dir/'map_full_colored.ply'}")
    print(f"[DONE] no underground:{out_dir/'map_no_underground.ply'}")

if __name__ == "__main__":
    main()
