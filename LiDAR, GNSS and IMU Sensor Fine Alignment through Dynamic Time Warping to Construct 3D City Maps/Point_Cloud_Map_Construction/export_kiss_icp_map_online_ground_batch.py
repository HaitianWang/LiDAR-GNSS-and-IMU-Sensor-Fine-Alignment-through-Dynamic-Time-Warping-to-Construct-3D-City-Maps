#!/usr/bin/env python3
import os, re, argparse, time
from pathlib import Path
import numpy as np
from tqdm import tqdm

# KISS-ICP
from kiss_icp.datasets import dataset_factory
from kiss_icp.pipeline import OdometryPipeline

# Ouster SDK
from ouster import sdk as osdk

# ========== I/O ==========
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

# ========== 颜色 ==========
TABLEAU10 = np.array([
    [ 31,119,180],[255,127, 14],[ 44,160, 44],[214, 39, 40],[148,103,189],
    [140, 86, 75],[227,119,194],[127,127,127],[188,189, 34],[ 23,190,207]
], dtype=np.uint8)
RED  = np.array([255, 0, 0], dtype=np.uint8)
GREY = np.array([128,128,128], dtype=np.uint8)
BLACK = np.array([0,0,0], dtype=np.uint8)
def chunk_color(cid): return TABLEAU10[cid % len(TABLEAU10)]

# ========== RANSAC 地面 ==========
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

def init_ground_plane(src, poses, xyz_lut,
                      frames=120, range_max=50.0,
                      pre_voxel=0.30, keep_low_ratio=0.3,
                      ransac_thresh=0.08, seed=0):
    pts_buf = []
    use_N = min(frames, poses.shape[0])
    for i in tqdm(range(use_N), desc="Init ground plane", unit="frame"):
        scan = src[i];  scan = scan[0] if isinstance(scan, (list, tuple)) else scan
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
        print("[Ground] No points; defaulting to Z+.")
        return np.array([0,0,1.], float), 0.0
    P = np.vstack(pts_buf)
    if len(P) > 200_000:
        P = P[np.random.default_rng(seed).choice(len(P), 200_000, replace=False)]
    n, d, _ = ransac_plane(P, max_iters=400, dist_thresh=ransac_thresh,
                           stop_inliers_ratio=0.6, seed=seed)
    print(f"[Ground] init plane: n={n}, d={d:.3f} (th={ransac_thresh})")
    return n, d

def ema_update_plane(n_old, d_old, n_new, d_new, alpha=0.85):
    n = alpha * n_old + (1 - alpha) * n_new
    n = n / (np.linalg.norm(n) + 1e-12)
    d = alpha * d_old + (1 - alpha) * d_new
    return n, d

def fit_plane_svd(P):
    if len(P) < 100: return None
    c = P.mean(axis=0)
    _,_,Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[-1];  n = n if n[2] >= 0 else -n
    d = -float(n @ c)
    return n, d

# ========== 每对(pcap,json)的核心处理 ==========
def process_one_pair(pcap_path: Path, meta_path: Path, out_dir: Path, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Processing ===\nPCAP: {pcap_path}\nMETA: {meta_path}\nOUT : {out_dir}\n")

    # 1) 里程计
    dataset = dataset_factory(dataloader="ouster",
                              data_dir=pcap_path,
                              meta=meta_path)
    pipe = OdometryPipeline(dataset=dataset, visualize=False,
                            n_scans=args.n_scans, jump=0, max_range=args.max_range)
    t0 = time.time(); pipe.run()
    print(f"[KISS-ICP] finished in {time.time()-t0:.1f}s")
    poses = pipe.poses; N = poses.shape[0]

    # 2) Ouster 源 + LUT
    src = osdk.open_source(str(pcap_path), meta=[str(meta_path)],
                           collate=False, sensor_idx=0, index=True)
    info = getattr(src, "sensor_info", None) or getattr(src, "metadata", None)
    if isinstance(info, (list, tuple)): info = info[0]
    xyz_lut = osdk.core.XYZLut(info)

    # 3) 初始化地面
    ground_n = ground_d = None
    if args.use_ransac_ground:
        rth = args.ground_ransac_thresh if args.ground_ransac_thresh is not None else max(0.05, args.ground_above * 0.8)
        ground_n, ground_d = init_ground_plane(
            src, poses, xyz_lut,
            frames=args.ground_frames,
            range_max=min(args.max_range, 50.0),
            pre_voxel=max(0.25, args.voxel),
            keep_low_ratio=args.ground_low_ratio,
            ransac_thresh=rth,
            seed=0
        )

    # 4) 在线更新 + 融合着色
    all_pts, all_rgb = [], []
    ts_list = []
    chunk_id = 0
    cand_buf = []

    for i in tqdm(range(N), desc="Fuse & color", unit="frame",
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'):
        scan = src[i];  scan = scan[0] if isinstance(scan, (list,tuple)) else scan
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

        # 在线更新候选（紧贴当前平面的附近点）
        if args.ground_online and (ground_n is not None):
            s = pts @ ground_n + ground_d
            near = np.abs(s) <= args.ground_candidate_band
            if near.any():
                cand = pts[near]
                if len(cand) > 5000:
                    idx = np.random.default_rng(0).choice(len(cand), 5000, replace=False)
                    cand = cand[idx]
                cand_buf.append(cand)
            # 滑动窗口大小
            total = sum(len(c) for c in cand_buf)
            while total > args.ground_online_max_cands and len(cand_buf) > 1:
                total -= len(cand_buf[0]); cand_buf.pop(0)
            # 用 SVD 给出新平面 + EMA
            stack = np.vstack(cand_buf) if cand_buf else None
            fit = fit_plane_svd(stack) if stack is not None else None
            if fit is not None:
                n_new, d_new = fit
                ground_n, ground_d = ema_update_plane(ground_n, ground_d, n_new, d_new, alpha=args.ground_ema)

        # 上色（非对称厚度带）
        if ground_n is not None:
            s = pts @ ground_n + ground_d
            below = s < -args.ground_below
            on_g  = (~below) & (s <=  args.ground_above)
            other = ~(below | on_g)
            colors = np.empty((len(pts),3), np.uint8)
            if below.any(): colors[below] = RED
            if on_g.any():  colors[on_g]  = GREY
            if other.any(): colors[other] = BLACK
        else:
            colors = np.tile(chunk_color(chunk_id), (len(pts),1))

        all_pts.append(pts); all_rgb.append(colors)

        if (i+1) % args.chunk_size == 0: chunk_id += 1

        # 可选：限制总点数
        if args.max_points > 0:
            total_pts = sum(len(x) for x in all_pts)
            if total_pts >= args.max_points:
                print(f"[WARN] reached max_points={args.max_points}, early stop at frame {i+1}/{N}")
                break

    # 汇总 & 全局体素
    if all_pts:
        all_pts = np.vstack(all_pts)
        all_rgb = np.vstack(all_rgb)
        all_pts, all_rgb = voxel_downsample_rgb(all_pts, all_rgb, voxel=args.final_voxel)

        # (A) 完整着色图（含红色地下 & 灰色地面 & 其他）
        save_ply_rgb(all_pts, all_rgb, out_dir / "map_full_colored.ply")

        # (B) 去除地下点（按红色RGB过滤）
        not_red = ~((all_rgb[:,0]==255) & (all_rgb[:,1]==0) & (all_rgb[:,2]==0))
        save_ply_rgb(all_pts[not_red], all_rgb[not_red], out_dir / "map_no_underground.ply")
    else:
        print("[WARN] No points aggregated; outputs skipped.")

    # 轨迹
    np.save(out_dir / "trajectory.npy", poses)
    write_tum(poses, ts_list, out_dir / "poses_tum.txt")
    print(f"[DONE] poses: {out_dir/'poses_tum.txt'}")
    print(f"[DONE] full colored: {out_dir/'map_full_colored.ply'}")
    print(f"[DONE] no underground: {out_dir/'map_no_underground.ply'}")


# ========== 自动配对 ==========
def is_junk(path: Path) -> bool:
    name = path.name
    if name.startswith("._"):   # AppleDouble
        return True
    if name in {".DS_Store", "Thumbs.db"}:
        return True
    try:
        return path.stat().st_size == 0
    except Exception:
        return True

SERIAL_RE = re.compile(r"(\d{10,})")  # 例如 122313001294

def match_json_for_pcap(pcap: Path, jsons: list[Path]) -> Path | None:
    # normalize AppleDouble names: prefer real file over ._ shadow
    if pcap.name.startswith("._"):
        alt = pcap.with_name(pcap.name[2:])
        if alt.exists():
            pcap = alt
# 1) 同名（stem 相同）
    same = pcap.with_suffix(".json")
    if same.exists():
        return same

    # 2) 同目录仅有一个 .json
    siblings = [j for j in jsons if j.parent == pcap.parent]
    if len(siblings) == 1:
        return siblings[0]

    # 3) 通过序列号匹配
    m = SERIAL_RE.search(pcap.name)
    if m:
        sn = m.group(1)
        candidates = [j for j in jsons if sn in j.name]
        if len(candidates) == 1:
            return candidates[0]

    return None

def find_pairs(root: Path, recursive: bool=False) -> list[tuple[Path, Path]]:
    if recursive:
        pcaps = [p for p in sorted(root.rglob("*.pcap")) if not is_junk(p)]
        jsons = [j for j in sorted(root.rglob("*.json")) if not is_junk(j)]
    else:
        pcaps = [p for p in sorted(root.glob("*.pcap")) if not is_junk(p)]
        jsons = [j for j in sorted(root.glob("*.json")) if not is_junk(j)]

    pairs = []
    for p in pcaps:
        j = match_json_for_pcap(p, jsons)
        if j is None:
            print(f"[SKIP] No matching .json for {p}")
            continue
        pairs.append((p, j))
    return pairs

# ========== CLI ==========
def parse_args():
    ap = argparse.ArgumentParser(
        description="Batch KISS-ICP fusion with online ground extraction (pcap/json auto-pair)."
    )
    # 单文件模式
    ap.add_argument("--pcap", type=Path, help="Path to Ouster .pcap")
    ap.add_argument("--meta", type=Path, help="Path to Ouster metadata .json")
    # 目录/文件入口（自动配对）
    ap.add_argument("--data", type=Path, help="A directory (batch) or a single .pcap file")
    ap.add_argument("--recursive", action="store_true", help="Search subfolders when --data is a directory")
    # 输出根目录
    ap.add_argument("--out", type=Path, required=True, help="Output root directory")

    # 里程计/融合参数
    ap.add_argument("--n_scans", type=int, default=-1)
    ap.add_argument("--max_range", type=float, default=100.0)
    ap.add_argument("--voxel", type=float, default=0.20, help="Per-frame voxel")
    ap.add_argument("--final_voxel", type=float, default=0.20, help="Global voxel")
    ap.add_argument("--chunk_size", type=int, default=100, help="Color-chunk size (frames)")
    ap.add_argument("--max_points", type=int, default=0, help="0=unlimited; >0 will early-stop when exceeded")

    # 地面相关
    ap.add_argument("--use_ransac_ground", action="store_true")
    ap.add_argument("--ground_frames", type=int, default=1)
    ap.add_argument("--ground_below", type=float, default=0.06)
    ap.add_argument("--ground_above", type=float, default=0.18)
    ap.add_argument("--ground_ransac_thresh", type=float, default=None)

    ap.add_argument("--ground_online", action="store_true", help="Enable online ground plane update")
    ap.add_argument("--ground_candidate_band", type=float, default=0.30,
                    help="|s|<=band considered near ground for online update")
    ap.add_argument("--ground_low_ratio", type=float, default=0.25,
                    help="Init: keep lowest X%% points per frame before RANSAC")
    ap.add_argument("--ground_ema", type=float, default=0.85,
                    help="EMA factor for plane update (0=new only, 1=freeze)")
    ap.add_argument("--ground_online_max_cands", type=int, default=200_000,
                    help="Max candidates kept in online buffer")

    args = ap.parse_args()
    # 合法性检查
    if args.data is None and (args.pcap is None or args.meta is None):
        ap.error("Provide either (--pcap AND --meta) for single run, OR --data for auto-pair batch.")
    return args

def main():
    args = parse_args()
    out_root = args.out; out_root.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[Path, Path]] = []

    if args.data is not None:
        if args.data.is_file():
            if args.data.suffix.lower() != ".pcap":
                raise SystemExit(f"--data file must be a .pcap, got: {args.data}")
            # 在同目录找 json
            jsons = [*args.data.parent.glob("*.json")]
            meta = match_json_for_pcap(args.data, jsons)
            if meta is None:
                raise SystemExit(f"No matching .json for {args.data}")
            pairs = [(args.data, meta)]
        elif args.data.is_dir():
            pairs = find_pairs(args.data, recursive=args.recursive)
            if not pairs:
                raise SystemExit(f"No (pcap,json) pairs found in {args.data} (recursive={args.recursive})")
        else:
            raise SystemExit(f"--data path not found: {args.data}")

    if args.pcap is not None and args.meta is not None:
        if not args.pcap.exists(): raise SystemExit(f"PCAP not found: {args.pcap}")
        if not args.meta.exists(): raise SystemExit(f"META not found: {args.meta}")
        pairs.append((args.pcap, args.meta))

    # 去重（防重复加入）
    pairs = sorted(set(pairs))

    print(f"[INFO] Found {len(pairs)} pair(s).")
    for pcap, meta in pairs:
        sub_out = out_root / pcap.stem
        process_one_pair(pcap, meta, sub_out, args)

if __name__ == "__main__":
    main()
