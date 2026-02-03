# dump_scans_kitti_bin.py
import argparse, numpy as np
from pathlib import Path
from ouster import sdk as osdk
# 关键：单独引入 client 子模块来拿 ChanField
try:
    from ouster.sdk import client as osclient
except Exception:
    # 极少数环境旧路径
    import ouster.client as osclient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out",  required=True)
    ap.add_argument("--down_rows", type=int, default=64)  # 128->64（与常见权重一致）
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # 用 index=True + collate=False，支持随机索引且每次返回单帧
    src = osdk.open_source(args.pcap, meta=[args.meta], collate=False, sensor_idx=0, index=True)

    # 取 SensorInfo 构建 XYZ LUT
    info = getattr(src, "sensor_info", None) or getattr(src, "metadata", None)
    if isinstance(info, (list, tuple)):
        info = info[0]
    xyz_lut = osdk.core.XYZLut(info)

    n = len(src)
    for i in range(n):
        scan = src[i]
        if isinstance(scan, (list, tuple)):  # 单传感器时也防御一次
            scan = scan[0]

        H, W = scan.h, scan.w
        xyz = xyz_lut(scan).astype(np.float32)  # (H, W, 3)

        # 反射率优先用 REFLECTIVITY；没有就退化为 SIGNAL/NEAR_IR；再不行就 0
        refl = None
        for field in (osclient.ChanField.REFLECTIVITY,
                      getattr(osclient.ChanField, "SIGNAL", None),
                      getattr(osclient.ChanField, "NEAR_IR", None)):
            if field is None:
                continue
            try:
                refl = scan.field(field).astype(np.float32)  # (H, W)
                break
            except Exception:
                pass
        if refl is None:
            refl = np.zeros((H, W), dtype=np.float32)

        # 可选：把 128 线压到 64 线（很多预训练模型是 64 线）
        if args.down_rows and H != args.down_rows:
            stride = max(1, H // args.down_rows)
            xyz = xyz[::stride, :, :]
            refl = refl[::stride, :]
            H = xyz.shape[0]

        pts = xyz.reshape(-1, 3)
        rem = refl.reshape(-1, 1)
        out_arr = np.hstack([pts, rem]).astype(np.float32)  # (N,4) -> (x,y,z,remission)

        (out / f"{i:06d}.bin").write_bytes(out_arr.tobytes())

        if i % 100 == 0:
            print(f"[dump] {i+1}/{n}")

    print(f"[DONE] wrote KITTI-style .bin to: {out}")

if __name__ == "__main__":
    main()
