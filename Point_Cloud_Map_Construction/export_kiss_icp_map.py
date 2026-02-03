#!/usr/bin/env python3
import os, argparse, time
from pathlib import Path
import numpy as np

# KISS-ICP
from kiss_icp.datasets import dataset_factory
from kiss_icp.pipeline import OdometryPipeline

# Ouster SDK
from ouster import sdk as osdk

def write_tum(poses, stamps, out_path):
    out = []
    for T, ts in zip(poses, stamps):
        R = T[:3, :3]
        t = T[:3, 3]
        # rotation -> quaternion (w,x,y,z) —— 简单 trace 法
        tr = R[0,0] + R[1,1] + R[2,2]
        if tr > 0:
            qw = np.sqrt(1.0 + tr) / 2.0
            qx = (R[2,1] - R[1,2]) / (4.0 * qw + 1e-12)
            qy = (R[0,2] - R[2,0]) / (4.0 * qw + 1e-12)
            qz = (R[1,0] - R[0,1]) / (4.0 * qw + 1e-12)
        else:
            # 防数值极端（很少遇到）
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

def save_ply(points, ply_path):
    points = points.astype(np.float32)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(ply_path, "w") as f:
        f.write(header)
        np.savetxt(f, points, fmt="%.6f")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True, help="Path to Ouster .pcap")
    ap.add_argument("--meta", required=True, help="Path to Ouster metadata .json")
    ap.add_argument("--out",  required=True, help="Output directory")
    ap.add_argument("--n_scans", type=int, default=-1, help="Number of scans to process (-1 = all)")
    ap.add_argument("--max_range", type=float, default=100.0)
    ap.add_argument("--voxel", type=float, default=0.20, help="Voxel size (m) for downsampling")
    ap.add_argument("--max_points", type=int, default=5_000_000, help="Max points in final map")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 用 KISS-ICP 做里程计（不打开可视化）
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

    # 取出位姿与帧数
    poses = pipe.poses  # shape: [N, 4, 4]
    N = poses.shape[0]

    # 2) 用 Ouster SDK 读取原始帧，按位姿拼合点云
    src = osdk.open_source(
        args.pcap,
        meta=[args.meta],
        collate=False,      # 单帧返回 LidarScan
        sensor_idx=0,
        index=True          # 支持 src[i]
    )

    # 取得 SensorInfo（0.15 推荐 sensor_info；老版本 fallback metadata）
    info = getattr(src, "sensor_info", None)
    if info is None:
        info = getattr(src, "metadata", None)  # DEPRECATED，但做兜底
    if isinstance(info, (list, tuple)):
        info = info[0]
    xyz_lut = osdk.core.XYZLut(info)

    all_pts = []
    ts_list = []
    kept = 0

    for i in range(N):
        scan = src[i]
        # 某些模式下可能返回 [scan]，做兜底
        if isinstance(scan, (list, tuple)):
            scan = scan[0]

        # 时间戳（纳秒 -> 秒）
        ts_arr = getattr(scan, "timestamp", None)
        ts = float(ts_arr[0]) * 1e-9 if ts_arr is not None else float(i)
        ts_list.append(ts)

        # 生成 XYZ（(H,W,3)）
        xyz = xyz_lut(scan)
        pts = xyz.reshape(-1, 3)

        # 距离裁剪
        dist = np.linalg.norm(pts, axis=1)
        mask = np.isfinite(dist) & (dist > 0) & (dist <= args.max_range)
        pts = pts[mask]

        # 每帧体素下采样
        pts = voxel_downsample(pts, voxel=args.voxel)

        # 变换到全局
        T = poses[i]
        R, t = T[:3, :3], T[:3, 3]
        pts = (pts @ R.T) + t

        all_pts.append(pts)
        kept += len(pts)
        if kept >= args.max_points:
            print(f"[WARN] reached max_points={args.max_points}, early stop at frame {i+1}/{N}")
            break

    all_pts = np.vstack(all_pts) if all_pts else np.empty((0, 3), dtype=np.float32)
    # 全局再体素一次，进一步压缩
    all_pts = voxel_downsample(all_pts, voxel=args.voxel)

    # 3) 输出
    np.save(out_dir / "trajectory.npy", poses)
    write_tum(poses[:len(ts_list)], ts_list, out_dir / "poses_tum.txt")
    save_ply(all_pts, out_dir / "map.ply")

    print(f"[DONE] poses: {out_dir/'poses_tum.txt'}")
    print(f"[DONE] map:   {out_dir/'map.ply'}  (points={len(all_pts)})")

if __name__ == "__main__":
    main()
