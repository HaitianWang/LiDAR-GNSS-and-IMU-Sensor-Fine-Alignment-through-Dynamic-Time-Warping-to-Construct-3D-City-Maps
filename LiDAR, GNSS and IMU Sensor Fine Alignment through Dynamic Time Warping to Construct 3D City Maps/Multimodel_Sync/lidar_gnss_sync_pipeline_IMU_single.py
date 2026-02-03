import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.interpolate import interp1d
import os
import time
import traceback
from scipy.ndimage import median_filter
import matplotlib
from sklearn.metrics import mean_squared_error
from scapy.all import rdpcap, wrpcap
from scipy.spatial.transform import Rotation
import open3d as o3d
from ouster.sdk import client, pcap
import dpkt
import dpkt.pcap

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

def parse_arguments():
    parser = argparse.ArgumentParser(description='Process and synchronize LIDAR and IMU data')
    parser.add_argument('--mapping_file', type=str, help='Text file with IMU folder and LIDAR file mapping')
    parser.add_argument('--lidar_dir', type=str, default='', help='Base directory for LIDAR files')
    parser.add_argument('--imu_dir', type=str, default='', help='Base directory for IMU files')
    parser.add_argument('--output_dir', type=str, default='output', help='Directory to save output files')
    parser.add_argument('--stationary_threshold', type=float, default=0.3,
                        help='Velocity threshold for determining stationary state (m/s)')
    parser.add_argument('--min_stationary_duration', type=float, default=2.0,
                        help='Minimum duration of stationary segments (seconds)')
    parser.add_argument('--process_pcap', action='store_true',
                        help='Process raw PCAP files to generate velocity data')

    return parser.parse_args()

def load_sensor_data(lidar_file):
    """Extract timestamps from LiDAR PCAP file."""
    json_path = lidar_file + ".json"
    pcap_path = lidar_file + ".pcap"

    print(f"Reading metadata from: {json_path}")
    print(f"Reading PCAP from: {pcap_path}")

    lidar_timestamps = []

    try:
        # Read packet timestamps from PCAP
        with open(pcap_path, 'rb') as f:
            pcap_reader = dpkt.pcap.Reader(f)
            packet_timestamps = [timestamp for timestamp, _ in pcap_reader]

        if packet_timestamps:
            # Sort timestamps and create evenly spaced frame timestamps
            packet_timestamps.sort()
            start_time = packet_timestamps[0]
            end_time = packet_timestamps[-1]
            duration = end_time - start_time

            # Estimate frames at 10Hz
            estimated_frames = int(duration * 10)
            if estimated_frames > 0:
                lidar_timestamps = np.linspace(start_time, end_time, estimated_frames)
                print(f"Created {len(lidar_timestamps)} estimated frame timestamps")
            else:
                print("Duration too short to estimate frames")
    except Exception as e:
        print(f"Error processing PCAP file: {e}")

    # Fall back to synthetic timestamps if needed
    if len(lidar_timestamps) == 0:
        print("WARNING: Using synthetic timestamps.")
        start_time = time.time() - 100
        lidar_timestamps = np.linspace(start_time, start_time + 100, 1000)

    return lidar_timestamps

def estimate_velocity_from_lidar(lidar_file_path):
    """Estimate velocity from LiDAR point cloud data."""
    print("Starting velocity estimation from LiDAR point cloud...")

    json_path = f"{lidar_file_path}.json"
    pcap_path = f"{lidar_file_path}.pcap"

    # Load timestamps
    lidar_timestamps = load_sensor_data(lidar_file_path)

    # Read metadata
    try:
        with open(json_path, 'r') as f:
            metadata_json = f.read()
            metadata = client.SensorInfo(metadata_json)
        print("Successfully read metadata")
    except Exception as e:
        print(f"Failed to read metadata: {e}")
        return pd.DataFrame()

    # Initialize scan source
    try:
        source = pcap.PcapScanSource(pcap_path).single_source(0)
        metadata = source.metadata
        print("Successfully initialized scan source")
    except Exception as e:
        print(f"Method 1 failed: {e}")

        try:
            source = client.Scans.stream(pcap.Pcap(pcap_path), metadata)
            print("Successfully used client.Scans.stream")
        except Exception as e2:
            print(f"Method 2 also failed: {e2}")

            try:
                from ouster.sdk import client as ouster_client
                source = ouster_client.Scans.stream(pcap.Pcap(pcap_path), metadata)
                print("Successfully used legacy API")
            except Exception as e3:
                print(f"All methods failed: {e3}")
                return pd.DataFrame()

    # Initialize XYZ lookup table
    try:
        xyz_lut = client.XYZLut(metadata)
        print("Successfully initialized XYZ lookup table")
    except Exception as e:
        print(f"Failed to initialize XYZ lookup table: {e}")
        return pd.DataFrame()

    velocities = []

    prev_scan = None
    prev_timestamp = None
    prev_transform = np.eye(4)

    icp_threshold = 0.1
    timestamp_index = 0

    print("Processing scans...")

    # Process each scan
    for i, scan in enumerate(source):
        try:
            # Extract XYZ points
            xyz_points = xyz_lut(scan)
            points = xyz_points.reshape(-1, 3)

            # Filter points
            x_valid = np.abs(points[:, 0]) < 100
            y_valid = np.abs(points[:, 1]) < 100
            z_valid = np.abs(points[:, 2]) < 10
            norms = np.linalg.norm(points, axis=1)
            distance_valid = norms > 0.5

            valid_mask = np.logical_and.reduce((x_valid, y_valid, z_valid, distance_valid))
            valid_indices = np.where(valid_mask)[0]

            if len(valid_indices) < 1000:
                if i % 100 == 0:
                    print(f"Scan {i}: Insufficient valid points ({len(valid_indices)}), skipping")
                continue

            filtered_points = points[valid_indices]

            # Create point cloud
            current_cloud = o3d.geometry.PointCloud()
            current_cloud.points = o3d.utility.Vector3dVector(filtered_points)

            # Get timestamp
            if len(lidar_timestamps) > 0 and timestamp_index < len(lidar_timestamps):
                current_timestamp = float(lidar_timestamps[timestamp_index])
                timestamp_index += 1
            else:
                # Fall back to scan timestamp
                timestamp = scan.timestamp
                if isinstance(timestamp, np.ndarray):
                    if timestamp.size > 0:
                        current_timestamp = float(timestamp.flat[0]) / 1e9
                    else:
                        current_timestamp = time.time()
                else:
                    current_timestamp = float(timestamp) / 1e9

            # Compare with previous scan
            if prev_scan is not None and prev_timestamp is not None:
                dt = float(current_timestamp - prev_timestamp)

                if dt <= 0:
                    print(f"Scan {i}: Invalid time difference ({dt}), skipping")
                    continue

                # Downsample point clouds
                voxel_size = 0.1
                current_cloud_down = current_cloud.voxel_down_sample(voxel_size)
                prev_cloud_down = prev_scan.voxel_down_sample(voxel_size)

                # Compute normals
                current_cloud_down.estimate_normals(
                    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=30))
                prev_cloud_down.estimate_normals(
                    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=30))

                # Perform ICP registration
                result = o3d.pipelines.registration.registration_icp(
                    current_cloud_down,
                    prev_cloud_down,
                    icp_threshold,
                    np.eye(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
                )

                # Get transformation
                transform = np.array(result.transformation, copy=True)
                current_transform = np.matmul(prev_transform, np.linalg.inv(transform))

                # Calculate velocity
                translation = transform[:3, 3]
                translation_norm = float(np.linalg.norm(translation))
                velocity = translation_norm / dt

                # Calculate rotation
                rotation_matrix = np.array(transform[:3, :3], copy=True)
                try:
                    rot = Rotation.from_matrix(rotation_matrix)
                    euler_angles = rot.as_euler('xyz', degrees=True)

                    velocity_entry = {
                        'timestamp': float(current_timestamp),
                        'velocity_ms': float(velocity),
                        'displacement_m': float(translation_norm),
                        'time_diff_s': float(dt),
                        'rotation_x_deg': float(euler_angles[0]),
                        'rotation_y_deg': float(euler_angles[1]),
                        'rotation_z_deg': float(euler_angles[2]),
                        'translation_x': float(translation[0]),
                        'translation_y': float(translation[1]),
                        'translation_z': float(translation[2]),
                        'scan_index': i,
                    }

                    velocities.append(velocity_entry)

                    if i % 100 == 0:
                        print(f"Scan {i}: Velocity = {velocity:.2f} m/s, Displacement = {translation_norm:.2f} m")
                except Exception:
                    velocity_entry = {
                        'timestamp': float(current_timestamp),
                        'velocity_ms': float(velocity),
                        'displacement_m': float(translation_norm),
                        'time_diff_s': float(dt),
                        'translation_x': float(translation[0]),
                        'translation_y': float(translation[1]),
                        'translation_z': float(translation[2]),
                        'scan_index': i,
                    }
                    velocities.append(velocity_entry)

                prev_transform = current_transform

            prev_scan = current_cloud
            prev_timestamp = current_timestamp

        except Exception as e:
            if i % 100 == 0:
                print(f"Error processing scan {i}: {str(e)}")
            continue

    # Create and save velocity dataframe
    if len(velocities) > 0:
        velocity_df = pd.DataFrame(velocities)

        # Add derived columns
        velocity_df['velocity_ms_smoothed'] = velocity_df['velocity_ms'].rolling(
            window=5, center=True).median().fillna(velocity_df['velocity_ms'])
        velocity_df['velocity_kmh'] = velocity_df['velocity_ms'] * 3.6
        velocity_df['velocity_kmh_smoothed'] = velocity_df['velocity_ms_smoothed'] * 3.6

        # Save to CSV
        output_path = f"{lidar_file_path}_velocity_data.csv"
        velocity_df.to_csv(output_path, index=False)
        print(f"Velocity data saved to: {output_path}")

        # Show summary statistics
        avg_velocity = velocity_df['velocity_kmh_smoothed'].mean()
        max_velocity = velocity_df['velocity_kmh_smoothed'].max()
        total_distance = velocity_df['displacement_m'].sum()

        print(f"\nVelocity Statistics:")
        print(f"Average velocity: {avg_velocity:.2f} km/h")
        print(f"Maximum velocity: {max_velocity:.2f} km/h")
        print(f"Total distance: {total_distance:.2f} meters")

        return velocity_df
    else:
        print("Unable to calculate velocity data")
        return pd.DataFrame()

def read_data_files(imu_file, lidar_file):
    print(f"Reading data files...")
    imu_data = pd.read_csv(imu_file)
    lidar_data = pd.read_csv(lidar_file)

    print(f"IMU data: {imu_data.shape[0]} rows, {imu_data.shape[1]} columns")
    print(f"LIDAR data: {lidar_data.shape[0]} rows, {lidar_data.shape[1]} columns")

    return imu_data, lidar_data

def preprocess_imu_data(imu_data):
    # 只使用x和y轴计算水平速度大小
    imu_data['velocity_ms'] = np.sqrt(
        imu_data['vel[0]']**2 +
        imu_data['vel[1]']**2
    ) / imu_data['dt']  # 将增量速度转换为速度

    imu_data['velocity_kmh'] = imu_data['velocity_ms'] * 3.6

    # 计算角速度大小
    imu_data['angular_velocity'] = np.sqrt(
        imu_data['theta[0]']**2 +
        imu_data['theta[1]']**2 +
        imu_data['theta[2]']**2
    ) / imu_data['dt']

    # 创建相对时间
    imu_start_time = imu_data['time'].iloc[0]
    imu_data['relative_time'] = imu_data['time'] - imu_start_time

    # 保留原始时间戳
    imu_data['original_timestamp'] = imu_data['time']

    return imu_data

def preprocess_lidar_data(lidar_data):
    lidar_start_time = lidar_data['timestamp'].iloc[0]
    lidar_data['relative_time'] = lidar_data['timestamp'] - lidar_start_time
    lidar_data['original_timestamp'] = lidar_data['timestamp']
    return lidar_data

def filter_outliers(data, velocity_col='velocity_ms', window_size=5, zscore_threshold=3.0):
    filtered_data = data.copy()
    velocity = filtered_data[velocity_col].values
    filtered_velocity = median_filter(velocity, size=window_size)
    velocity_mean = np.mean(filtered_velocity)
    velocity_std = np.std(filtered_velocity)
    zscores = np.abs((filtered_velocity - velocity_mean) / velocity_std)
    outliers = zscores > zscore_threshold
    filtered_data['velocity_filtered'] = filtered_velocity
    filtered_data['is_outlier'] = outliers
    num_outliers = np.sum(outliers)
    print(f"Detected {num_outliers} outliers ({num_outliers/len(data)*100:.2f}%)")
    return filtered_data

def detect_stationary_periods(data, time_col='relative_time', velocity_col='velocity_filtered',
                             threshold=0.3, min_duration=2.0, sensor_type='imu',
                             fluctuation_threshold=0.05, window_size=5):

    # 根据传感器类型选择适当的门槛值
    if isinstance(threshold, dict):
        sensor_threshold = threshold.get(sensor_type, 0.3)
    else:
        sensor_threshold = threshold

    print(f"Detecting stationary segments for {sensor_type.upper()} "
          f"(velocity threshold = {sensor_threshold} m/s, "
          f"fluctuation threshold = {fluctuation_threshold} m/s, "
          f"minimum duration = {min_duration} seconds)...")

    # 1. 计算速度的滚动标准差 (表示波动程度)
    data['velocity_std'] = data[velocity_col].rolling(window=window_size, center=True).std().fillna(0)

    # 2. 同时满足两个条件:
    #   a. 速度低于门槛值
    #   b. 速度波动(标准差)低于波动门槛值
    is_low_velocity = data[velocity_col] < sensor_threshold
    is_low_fluctuation = data['velocity_std'] < fluctuation_threshold
    is_stationary = is_low_velocity & is_low_fluctuation

    # 找出状态变化点
    state_changes = np.diff(is_stationary.astype(int))
    start_indices = np.where(state_changes == 1)[0] + 1
    end_indices = np.where(state_changes == -1)[0] + 1

    if is_stationary.iloc[0]:
        start_indices = np.insert(start_indices, 0, 0)
    if is_stationary.iloc[-1]:
        end_indices = np.append(end_indices, len(data))

    min_length = min(len(start_indices), len(end_indices))
    start_indices = start_indices[:min_length]
    end_indices = end_indices[:min_length]

    # 构建满足最小持续时间要求的静止段
    stationary_periods = []
    for start_idx, end_idx in zip(start_indices, end_indices):
        start_time = data[time_col].iloc[start_idx]
        end_time = data[time_col].iloc[end_idx-1]
        duration = end_time - start_time

        if duration >= min_duration:
            segment_data = data.iloc[start_idx:end_idx]
            stationary_periods.append({
                'start_idx': start_idx,
                'end_idx': end_idx,
                'start_time': start_time,
                'end_time': end_time,
                'duration': duration,
                'mean_velocity': segment_data[velocity_col].mean(),
                'max_velocity': segment_data[velocity_col].max(),
                'velocity_std': segment_data[velocity_col].std(),  # 保存波动指标
                'points_count': len(segment_data)
            })

    print(f"Detected {len(stationary_periods)} qualifying stationary segments for {sensor_type.upper()}")

    # 可视化检测结果（可选）
    if len(stationary_periods) > 0:
        # 添加标记列以便于后续可视化
        data['is_stationary'] = is_stationary

        # 计算统计数据
        total_stationary_time = sum(p['duration'] for p in stationary_periods)
        total_time = data[time_col].max() - data[time_col].min()
        stationary_percentage = (total_stationary_time / total_time) * 100 if total_time > 0 else 0

        print(f"Total stationary time: {total_stationary_time:.1f}s ({stationary_percentage:.1f}% of recording)")

    return stationary_periods

def match_stationary_periods(imu_periods, lidar_periods, max_time_diff=30.0):
    if not imu_periods or not lidar_periods:
        print("Warning: One or more sensors have no detected stationary segments, cannot match based on stationary segments")
        return None

    print("\nMatching stationary segments...")
    offsets = []

    for imu_period in imu_periods:
        for lidar_period in lidar_periods:
            imu_mid = (imu_period['start_time'] + imu_period['end_time']) / 2
            lidar_mid = (lidar_period['start_time'] + lidar_period['end_time']) / 2
            offset = imu_mid - lidar_mid

            if abs(offset) <= max_time_diff:
                duration_similarity = min(imu_period['duration'], lidar_period['duration']) / \
                                     max(imu_period['duration'], lidar_period['duration'])
                velocity_similarity = 1.0 - abs(imu_period['mean_velocity'] - lidar_period['mean_velocity']) / \
                                     max(0.1, max(imu_period['mean_velocity'], lidar_period['mean_velocity']))
                match_score = duration_similarity * 0.7 + velocity_similarity * 0.3

                offsets.append({
                    'offset': offset,
                    'imu_period': imu_period,
                    'lidar_period': lidar_period,
                    'duration_similarity': duration_similarity,
                    'velocity_similarity': velocity_similarity,
                    'match_score': match_score
                })

    if not offsets:
        print("Warning: No stationary segment matches found within reasonable range")
        return None

    offsets.sort(key=lambda x: x['match_score'], reverse=True)
    clusters = []
    tolerance = 1.0

    for offset_data in offsets:
        offset_val = offset_data['offset']
        assigned = False

        for cluster in clusters:
            cluster_mean = np.mean([o['offset'] for o in cluster])
            if abs(offset_val - cluster_mean) < tolerance:
                cluster.append(offset_data)
                assigned = True
                break

        if not assigned:
            clusters.append([offset_data])

    clusters.sort(key=lambda c: len(c), reverse=True)

    for i, cluster in enumerate(clusters[:3]):
        mean_offset = np.mean([o['offset'] for o in cluster])
        mean_score = np.mean([o['match_score'] for o in cluster])
        print(f"Offset cluster {i+1}: {len(cluster)} matches, average offset = {mean_offset:.2f} seconds, average score = {mean_score:.4f}")

        for match in sorted(cluster, key=lambda x: x['match_score'], reverse=True)[:2]:
            imu_period = match['imu_period']
            lidar_period = match['lidar_period']
            print(f"  - IMU stationary segment: {imu_period['start_time']:.1f}s - {imu_period['end_time']:.1f}s "
                  f"(duration {imu_period['duration']:.1f}s, average velocity {imu_period['mean_velocity']:.2f}m/s)")
            print(f"    matched with LIDAR stationary segment: {lidar_period['start_time']:.1f}s - {lidar_period['end_time']:.1f}s "
                  f"(duration {lidar_period['duration']:.1f}s, average velocity {lidar_period['mean_velocity']:.2f}m/s)")
            print(f"    score: {match['match_score']:.4f}")

    if clusters:
        best_cluster = clusters[0]
        best_offset = np.mean([o['offset'] for o in best_cluster])
        return best_offset

    return None

def resample_data(time, values, start_time, end_time, sample_rate):
    new_times = np.arange(start_time, end_time, 1.0/sample_rate)
    interp_func = interp1d(time, values, kind='linear', bounds_error=False, fill_value='extrapolate')
    new_values = interp_func(new_times)
    return new_times, new_values

def xcorr_based_sync(imu_times, imu_velocities, lidar_times, lidar_velocities,
                     sample_rate=10, max_lag_seconds=30):
    print("\nCalculating time offset using cross-correlation method...")
    min_len = min(len(imu_velocities), len(lidar_velocities))
    window_size = min(min_len, int(30 * sample_rate))

    imu_vel_norm = (imu_velocities[:window_size] - np.mean(imu_velocities[:window_size])) / np.std(imu_velocities[:window_size])
    lidar_vel_norm = (lidar_velocities[:window_size] - np.mean(lidar_velocities[:window_size])) / np.std(lidar_velocities[:window_size])

    max_lag_samples = min(window_size, int(max_lag_seconds * sample_rate))
    correlation = signal.correlate(imu_vel_norm, lidar_vel_norm, mode='full')
    lags = signal.correlation_lags(len(imu_vel_norm), len(lidar_vel_norm), mode='full')

    valid_indices = (lags >= -max_lag_samples) & (lags <= max_lag_samples)
    valid_lags = lags[valid_indices]
    valid_correlation = correlation[valid_indices]

    best_lag_idx = np.argmax(valid_correlation)
    best_lag = valid_lags[best_lag_idx]
    time_offset = best_lag / sample_rate

    print(f"Cross-correlation best time offset: {time_offset:.2f} seconds (lag = {best_lag} samples, correlation coefficient = {valid_correlation[best_lag_idx]:.4f})")
    return time_offset

def apply_time_offset(imu_data, lidar_data, time_offset):
    imu_aligned = imu_data.copy()
    lidar_aligned = lidar_data.copy()

    imu_aligned['original_time'] = imu_aligned['relative_time'].copy()
    lidar_aligned['original_time'] = lidar_aligned['relative_time'].copy()

    imu_aligned['synced_time'] = imu_aligned['relative_time'] - time_offset
    lidar_aligned['synced_time'] = lidar_aligned['relative_time']

    return imu_aligned, lidar_aligned

def trim_synchronized_data(imu_data, lidar_data):
    imu_min = imu_data['synced_time'].min()
    imu_max = imu_data['synced_time'].max()
    lidar_min = lidar_data['synced_time'].min()
    lidar_max = lidar_data['synced_time'].max()

    common_start = max(imu_min, lidar_min)
    common_end = min(imu_max, lidar_max)

    print(f"\nCommon time range after synchronization: {common_start:.2f} to {common_end:.2f} seconds")

    imu_trimmed = imu_data[(imu_data['synced_time'] >= common_start) &
                           (imu_data['synced_time'] <= common_end)].copy()
    lidar_trimmed = lidar_data[(lidar_data['synced_time'] >= common_start) &
                              (lidar_data['synced_time'] <= common_end)].copy()

    print(f"Trimmed IMU data: {imu_trimmed.shape[0]} rows (originally {imu_data.shape[0]} rows)")
    print(f"Trimmed LIDAR data: {lidar_trimmed.shape[0]} rows (originally {lidar_data.shape[0]} rows)")

    return imu_trimmed, lidar_trimmed, common_start, common_end

def evaluate_sync_quality(imu_synced, lidar_synced):
    common_times = np.linspace(
        max(imu_synced['synced_time'].min(), lidar_synced['synced_time'].min()),
        min(imu_synced['synced_time'].max(), lidar_synced['synced_time'].max()),
        1000
    )

    imu_interp = interp1d(imu_synced['synced_time'], imu_synced['velocity_filtered'],
                          kind='linear', bounds_error=False, fill_value='extrapolate')
    lidar_interp = interp1d(lidar_synced['synced_time'], lidar_synced['velocity_filtered'],
                           kind='linear', bounds_error=False, fill_value='extrapolate')

    imu_resampled = imu_interp(common_times)
    lidar_resampled = lidar_interp(common_times)

    correlation = np.corrcoef(imu_resampled, lidar_resampled)[0, 1]
    mse = mean_squared_error(imu_resampled, lidar_resampled)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(imu_resampled - lidar_resampled))

    stationary_threshold = 0.5
    stationary_indices = (imu_resampled < stationary_threshold) & (lidar_resampled < stationary_threshold)

    stationary_correlation = np.nan
    stationary_mse = np.nan

    if np.sum(stationary_indices) > 10:
        stationary_correlation = np.corrcoef(
            imu_resampled[stationary_indices],
            lidar_resampled[stationary_indices]
        )[0, 1]
        stationary_mse = mean_squared_error(
            imu_resampled[stationary_indices],
            lidar_resampled[stationary_indices]
        )

    return {
        'correlation': correlation,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'stationary_correlation': stationary_correlation,
        'stationary_mse': stationary_mse,
        'stationary_points': np.sum(stationary_indices)
    }

def get_absolute_time_bounds(imu_synced, lidar_synced):
    imu_start_idx = imu_synced['synced_time'].idxmin()
    imu_end_idx = imu_synced['synced_time'].idxmax()
    imu_start_timestamp = imu_synced.loc[imu_start_idx, 'original_timestamp']
    imu_end_timestamp = imu_synced.loc[imu_end_idx, 'original_timestamp']

    lidar_start_idx = lidar_synced['synced_time'].idxmin()
    lidar_end_idx = lidar_synced['synced_time'].idxmax()
    lidar_start_timestamp = lidar_synced.loc[lidar_start_idx, 'original_timestamp']
    lidar_end_timestamp = lidar_synced.loc[lidar_end_idx, 'original_timestamp']

    return {
        'imu_start': imu_start_timestamp,
        'imu_end': imu_end_timestamp,
        'lidar_start': lidar_start_timestamp,
        'lidar_end': lidar_end_timestamp
    }

def trim_pcap_with_scapy(input_file, output_file, start_time, end_time):
    print(f"Reading PCAP: {input_file}")
    try:
        packets = rdpcap(input_file)
        print(f"Total {len(packets)} Packets")
        print(f"Time Range: {start_time} - {end_time}")

        filtered_packets = [packet for packet in packets if start_time <= float(packet.time) <= end_time]
        print(f"{len(filtered_packets)} Packets are kept")
        print(f"Writing to {output_file}")
        wrpcap(output_file, filtered_packets)
        print("PCAP trimming done!")

        return len(filtered_packets)
    except Exception as e:
        print(f"Error during PCAP processing: {e}")
        return 0

def visualize_results(imu_data, lidar_data, imu_periods, lidar_periods,
                     imu_synced, lidar_synced, time_offset, output_dir,
                     common_start, common_end):
    os.makedirs(output_dir, exist_ok=True)
    for period in imu_periods:
        print(period)

    # Figure 1: Original data
    plt.figure(figsize=(12, 8))

    # IMU data
    plt.subplot(2, 1, 1)
    plt.plot(imu_data['relative_time'], imu_data['velocity_filtered'], 'b-', label='IMU Velocity (Filtered)')
    plt.plot(imu_data['relative_time'], imu_data['velocity_ms'], 'b--', alpha=0.3, label='Original Velocity')
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title('IMU Original Velocity Data and Stationary Segment Boundaries')
    plt.ylabel('Velocity (m/s)')
    plt.grid(False)  # Remove grid lines
    plt.legend()

    # LIDAR data
    plt.subplot(2, 1, 2)
    plt.plot(lidar_data['relative_time'], lidar_data['velocity_filtered'], 'r-', label='LIDAR Velocity (Filtered)')
    plt.plot(lidar_data['relative_time'], lidar_data['velocity_ms'], 'r--', alpha=0.3, label='Original Velocity')
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title('LIDAR Original Velocity Data and Stationary Segment Boundaries')
    plt.xlabel('Relative Time (seconds)')
    plt.ylabel('Velocity (m/s)')
    plt.grid(False)  # Remove grid lines
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1_Original_Data_and_Stationary_Segments.png'), dpi=300)

    # Figure 2: Synchronized data comparison
    plt.figure(figsize=(12, 6))
    plt.plot(imu_synced['synced_time'], imu_synced['velocity_filtered'], 'b-', label='IMU Velocity (Adjusted)')
    plt.plot(lidar_synced['synced_time'], lidar_synced['velocity_filtered'], 'r-', label='LIDAR Velocity')
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title(f'Synchronized Velocity Data (Offset = {time_offset:.2f} seconds)')
    plt.xlabel('Synchronized Time (seconds)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(False)  # Remove grid lines
    plt.savefig(os.path.join(output_dir, '2_Synchronized_Data.png'), dpi=300)

    # Figure 2.1: Synchronized IMU data
    plt.figure(figsize=(12, 6))
    plt.plot(imu_synced['synced_time'], imu_synced['velocity_filtered'], 'b-', label='IMU Velocity (Adjusted)')
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title(f'Synchronized Velocity Data (Offset = {time_offset:.2f} seconds)')
    plt.xlabel('Synchronized Time (seconds)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(False)  # Remove grid lines
    plt.savefig(os.path.join(output_dir, '2_1_Synchronized_Data.png'), dpi=300)

    # Figure 2.2: Synchronized LIDAR data
    plt.figure(figsize=(12, 6))
    plt.plot(lidar_synced['synced_time'], lidar_synced['velocity_filtered'], 'r-', label='LIDAR Velocity')
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title(f'Synchronized Velocity Data (Offset = {time_offset:.2f} seconds)')
    plt.xlabel('Synchronized Time (seconds)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(False)  # Remove grid lines
    plt.savefig(os.path.join(output_dir, '2_2_Synchronized_Data.png'), dpi=300)

    # Figure 3: Stationary segment matching
    plt.figure(figsize=(12, 6))
    imu_plot_time = imu_data['relative_time'] - time_offset
    plt.plot(imu_plot_time, imu_data['velocity_filtered'], 'b-', label='IMU Velocity (Time Adjusted)')
    plt.plot(lidar_data['relative_time'], lidar_data['velocity_filtered'], 'r-', label='LIDAR Velocity')
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title('Stationary Segment Matching Comparison')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(False)  # Remove grid lines
    plt.savefig(os.path.join(output_dir, '3_Stationary_Segment_Matching.png'), dpi=300)

    # Figure 3.1: LIDAR data only
    plt.figure(figsize=(12, 6))
    plt.plot(lidar_data['relative_time'], lidar_data['velocity_filtered'], 'r-', label='LIDAR Velocity')
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title('Stationary Segment Matching Comparison')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(False)  # Remove grid lines
    plt.savefig(os.path.join(output_dir, '3_1_Stationary_Segment_Matching.png'), dpi=300)

    # Figure 3.2: IMU data only
    plt.figure(figsize=(12, 6))
    plt.plot(imu_plot_time, imu_data['velocity_filtered'], 'b-', label='IMU Velocity (Time Adjusted)')
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title('Stationary Segment Matching Comparison')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(False)  # Remove grid lines
    plt.savefig(os.path.join(output_dir, '3_2_Stationary_Segment_Matching.png'), dpi=300)

    # Figure 4: Correlation comparison before and after synchronization
    plt.figure(figsize=(10, 10))

    # Before synchronization
    plt.subplot(2, 1, 1)
    min_time = max(imu_data['relative_time'].min(), lidar_data['relative_time'].min())
    max_time = min(imu_data['relative_time'].max(), lidar_data['relative_time'].max())
    common_times = np.linspace(min_time, max_time, 1000)

    imu_interp_before = interp1d(imu_data['relative_time'], imu_data['velocity_filtered'],
                                 kind='linear', bounds_error=False, fill_value='extrapolate')
    lidar_interp_before = interp1d(lidar_data['relative_time'], lidar_data['velocity_filtered'],
                                  kind='linear', bounds_error=False, fill_value='extrapolate')

    imu_vel_before = imu_interp_before(common_times)
    lidar_vel_before = lidar_interp_before(common_times)

    plt.scatter(imu_vel_before, lidar_vel_before, alpha=0.5)
    plt.plot([0, max(imu_vel_before.max(), lidar_vel_before.max())],
             [0, max(imu_vel_before.max(), lidar_vel_before.max())], 'k--')
    plt.xlim(0, 12)  # Set x-axis range to 0-10 m/s
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title('Velocity Correlation Before Synchronization')
    plt.xlabel('IMU Velocity (m/s)')
    plt.ylabel('LIDAR Velocity (m/s)')
    plt.grid(False)  # Remove grid lines

    corr_before = np.corrcoef(imu_vel_before, lidar_vel_before)[0, 1]
    plt.annotate(f'Correlation coefficient: {corr_before:.4f}',
                 xy=(0.05, 0.95), xycoords='axes fraction',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))

    # After synchronization
    plt.subplot(2, 1, 2)
    common_times_after = np.linspace(common_start, common_end, 1000)

    imu_interp_after = interp1d(imu_synced['synced_time'], imu_synced['velocity_filtered'],
                                kind='linear', bounds_error=False, fill_value='extrapolate')
    lidar_interp_after = interp1d(lidar_synced['synced_time'], lidar_synced['velocity_filtered'],
                                 kind='linear', bounds_error=False, fill_value='extrapolate')

    imu_vel_after = imu_interp_after(common_times_after)
    lidar_vel_after = lidar_interp_after(common_times_after)

    plt.scatter(imu_vel_after, lidar_vel_after, alpha=0.5)
    plt.plot([0, max(imu_vel_after.max(), lidar_vel_after.max())],
             [0, max(imu_vel_after.max(), lidar_vel_after.max())], 'k--')
    plt.xlim(0, 12)  # Set x-axis range to 0-10 m/s
    plt.ylim(0, 12)  # Set y-axis range to 0-10 m/s
    plt.title('Velocity Correlation After Synchronization')
    plt.xlabel('IMU Velocity (m/s)')
    plt.ylabel('LIDAR Velocity (m/s)')
    plt.grid(False)  # Remove grid lines

    corr_after = np.corrcoef(imu_vel_after, lidar_vel_after)[0, 1]
    plt.annotate(f'Correlation coefficient: {corr_after:.4f}',
                 xy=(0.05, 0.95), xycoords='axes fraction',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '4_Correlation_Comparison.png'), dpi=300)

    print(f"Visualization results saved to {output_dir} directory")

def read_mapping_file(file_path):
    mapping = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if len(parts) >= 2:
                    imu_folder = parts[0]
                    lidar_file = parts[1]
                    mapping.append((imu_folder, lidar_file))
    except Exception as e:
        print(f"Error reading mapping file: {e}")

    return mapping

def process_file_pair(imu_folder, lidar_file, base_dirs, output_dir, stationary_threshold, min_stationary_duration, thresholds, fluctuation_thresholds):
    imu_dir = base_dirs['imu']
    lidar_dir = base_dirs['lidar']

    # Create subfolder in output directory
    pair_output_dir = os.path.join(output_dir, f"{imu_folder}_{os.path.basename(lidar_file)}")
    os.makedirs(pair_output_dir, exist_ok=True)

    # Construct file paths
    imu_path = os.path.join(imu_dir, imu_folder, f"LOG_SN62417_{imu_folder}_0001_DID_PIMU.csv")
    lidar_csv_path = os.path.join(lidar_dir, f"{lidar_file}_velocity_data.csv")
    lidar_pcap_path = os.path.join(lidar_dir, f"{lidar_file}")

    print(f"\n{'='*80}")
    print(f"Processing pair: {imu_folder} - {lidar_file}")
    print(f"{'='*80}")
    print(f"IMU Data: {imu_path}")
    print(f"LIDAR CSV: {lidar_csv_path}")
    print(f"LIDAR PCAP: {lidar_pcap_path}")
    print(f"Output directory: {pair_output_dir}")

    # Check if files exist
    if not os.path.exists(imu_path):
        print(f"ERROR: IMU file not found: {imu_path}")
        return False
    if not os.path.exists(lidar_csv_path):
        print(f"ERROR: LIDAR CSV file not found: {lidar_csv_path}")
        return False

    try:
        # 1. Read data files
        imu_data, lidar_data = read_data_files(imu_path, lidar_csv_path)

        # 2. Data preprocessing
        imu_data = preprocess_imu_data(imu_data)
        lidar_data = preprocess_lidar_data(lidar_data)

        # 3. Outlier filtering
        imu_filtered = filter_outliers(imu_data, 'velocity_ms', window_size=5)
        lidar_filtered = filter_outliers(lidar_data, 'velocity_ms', window_size=5)

        # 4. Detect stationary segments
        imu_stationary_periods = detect_stationary_periods(
            imu_filtered,
            threshold=thresholds,
            fluctuation_threshold=fluctuation_thresholds['imu'],
            min_duration=min_stationary_duration,
            sensor_type='imu',
            window_size=7  # 设置合适的窗口大小
        )

        # 检测Lidar静止段
        lidar_stationary_periods = detect_stationary_periods(
            lidar_filtered,
            threshold=thresholds,
            fluctuation_threshold=fluctuation_thresholds['lidar'],
            min_duration=min_stationary_duration,
            sensor_type='lidar',
            window_size=5
        )

        # 5. Calculate time offset based on stationary segment matching
        stationary_offset = match_stationary_periods(imu_stationary_periods, lidar_stationary_periods)

        # 6. Verify time offset using cross-correlation method
        target_rate = 10  # Hz
        print(f"\nResampling data to {target_rate} Hz...")

        imu_times, imu_velocities = resample_data(
            imu_filtered['relative_time'].values,
            imu_filtered['velocity_filtered'].values,
            imu_filtered['relative_time'].min(),
            imu_filtered['relative_time'].max(),
            target_rate
        )

        lidar_times, lidar_velocities = resample_data(
            lidar_filtered['relative_time'].values,
            lidar_filtered['velocity_filtered'].values,
            lidar_filtered['relative_time'].min(),
            lidar_filtered['relative_time'].max(),
            target_rate
        )

        xcorr_offset = xcorr_based_sync(
            imu_times, imu_velocities,
            lidar_times, lidar_velocities,
            sample_rate=target_rate
        )

        # 7. Determine final time offset
        if stationary_offset is not None and xcorr_offset is not None:
            print(f"\nTime offset based on stationary segments: {stationary_offset:.2f} seconds")
            print(f"Time offset based on cross-correlation: {xcorr_offset:.2f} seconds")
            if abs(stationary_offset - xcorr_offset) < 2.0:
                time_offset = (stationary_offset + xcorr_offset) / 2
                print(f"Using average of both methods: {time_offset:.2f} seconds")
            else:
                time_offset = stationary_offset if stationary_offset is not None else xcorr_offset
                print(f"Methods show significant difference, prioritizing stationary segment result: {time_offset:.2f} seconds")
        else:
            time_offset = stationary_offset if stationary_offset is not None else xcorr_offset
            if time_offset is None:
                print("Error: Unable to determine time offset, skipping this pair")
                return False
            print(f"Using available offset result: {time_offset:.2f} seconds")

        # 8. Apply time offset
        print(f"\nApplying {time_offset:.2f} second time offset...")
        imu_aligned, lidar_aligned = apply_time_offset(
            imu_filtered, lidar_filtered, time_offset
        )

        # 9. Trim datasets to common time range
        imu_synced, lidar_synced, common_start, common_end = trim_synchronized_data(
            imu_aligned, lidar_aligned
        )

        # 10. Evaluate synchronization quality
        sync_quality = evaluate_sync_quality(imu_synced, lidar_synced)
        print("\nSynchronization quality assessment:")
        print(f"  - Correlation coefficient: {sync_quality['correlation']:.4f}")
        print(f"  - Mean squared error: {sync_quality['mse']:.4f}")
        print(f"  - Root mean squared error: {sync_quality['rmse']:.4f}")
        print(f"  - Mean absolute error: {sync_quality['mae']:.4f}")

        if not np.isnan(sync_quality['stationary_correlation']):
            print(f"  - Stationary segment correlation: {sync_quality['stationary_correlation']:.4f}")
            print(f"  - Stationary segment MSE: {sync_quality['stationary_mse']:.4f}")
            print(f"  - Stationary points: {sync_quality['stationary_points']}")

        # 11. Get absolute time bounds for PCAP trimming
        absolute_times = get_absolute_time_bounds(imu_synced, lidar_synced)
        print("\nAbsolute time bounds for synchronized data:")
        print(f"  IMU: {absolute_times['imu_start']:.4f} - {absolute_times['imu_end']:.4f}")
        print(f"  LIDAR: {absolute_times['lidar_start']:.4f} - {absolute_times['lidar_end']:.4f}")

        # 12. Save synchronized CSV data
        imu_output_path = os.path.join(pair_output_dir, f'{imu_folder}_imu_synchronized.csv')
        lidar_output_path = os.path.join(pair_output_dir, f'{lidar_file}_lidar_synchronized.csv')
        imu_synced.to_csv(imu_output_path, index=False)
        lidar_synced.to_csv(lidar_output_path, index=False)

        print(f"\nSynchronized data saved to:")
        print(f"  - {imu_output_path}")
        print(f"  - {lidar_output_path}")

        # 13. Trim PCAP file
        # pcap_input = lidar_pcap_path + ".pcap"
        # pcap_output = os.path.join(pair_output_dir, f"{lidar_file}_synced.pcap")
        # json_input = lidar_pcap_path + ".json"
        # json_output = os.path.join(pair_output_dir, f"{lidar_file}_synced.json")
        #
        # # Use LIDAR timestamps for PCAP trimming as they're likely in the same timebase
        # start_time = absolute_times['lidar_start']
        # end_time = absolute_times['lidar_end']
        #
        # if os.path.exists(pcap_input):
        #     trimmed_packets = trim_pcap_with_scapy(pcap_input, pcap_output, start_time, end_time)
        #     print(f"PCAP file trimmed and saved to: {pcap_output}")
        #
        #     # Copy the JSON metadata file to output directory
        #     if os.path.exists(json_input):
        #         import shutil
        #         shutil.copy2(json_input, json_output)
        #         print(f"JSON metadata copied to: {json_output}")
        #     else:
        #         print(f"Warning: JSON metadata file {json_input} not found")
        # else:
        #     print(f"Warning: PCAP file {pcap_input} not found. Skipping PCAP trimming.")

        # 14. Visualize results
        visualize_results(
            imu_filtered, lidar_filtered,
            imu_stationary_periods, lidar_stationary_periods,
            imu_synced, lidar_synced,
            time_offset, pair_output_dir,
            common_start, common_end
        )
        print(f"\nSynchronization and trimming complete for {imu_folder} - {lidar_file}")
        return True

    except Exception as e:
        import traceback
        print(f"Error processing {imu_folder} - {lidar_file}: {e}")
        traceback.print_exc()
        return False

def main():
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)

    # 手动指定一对文件
    imu_folder = "20250223_001646"
    lidar_file = "20250223_0016_OS-1-128_122313001294"

    noise_thresholds = {
    'imu': 4,
    'lidar': 0.3
    }

    fluctuation_thresholds = {
        'imu': 0.1,
        'lidar': 0.1
    }

    base_dirs = {
        'imu': args.imu_dir,
        'lidar': args.lidar_dir
    }

    # 处理原始LiDAR数据(如果需要)
    if args.process_pcap:
        print(f"\nGenerating velocity data from: {lidar_file}")
        lidar_path = os.path.join(args.lidar_dir, lidar_file)
        if os.path.exists(f"{lidar_path}.pcap") and os.path.exists(f"{lidar_path}.json"):
            velocity_df = estimate_velocity_from_lidar(lidar_path)
            if velocity_df.empty:
                print(f"Failed to extract velocity data from {lidar_file}")
                return
        else:
            print(f"Required files for {lidar_file} not found. Need both .pcap and .json")
            return

    # 处理单个文件对
    print(f"\nProcessing pair: {imu_folder} - {lidar_file}")

    result = process_file_pair(
        imu_folder,
        lidar_file,
        base_dirs,
        args.output_dir,
        args.stationary_threshold,
        args.min_stationary_duration,
        noise_thresholds,
        fluctuation_thresholds
    )

    if result:
        print("\nSynchronization completed successfully!")
    else:
        print("\nSynchronization failed!")

if __name__ == "__main__":
    main()
