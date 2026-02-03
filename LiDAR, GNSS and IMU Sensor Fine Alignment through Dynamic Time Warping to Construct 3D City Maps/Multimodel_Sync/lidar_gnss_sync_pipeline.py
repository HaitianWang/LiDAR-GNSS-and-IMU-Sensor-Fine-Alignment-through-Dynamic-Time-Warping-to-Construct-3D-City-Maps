#Usage
"""
python lidar_gnss_sync_pipeline.py --mapping_file /Volumes/Lidar/PerthCity14032025/pairs.txt --gnss_dir /Volumes/Lidar/PerthCity14032025 --lidar_dir /Users/wanxy124/Downloads/PerthScan14Mar --output_dir /Users/wanxy124/Downloads/PerthScan14Mar/synced_output --process_pcap
"""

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
    parser = argparse.ArgumentParser(description='Process and synchronize LIDAR and GNSS data')
    parser.add_argument('--mapping_file', type=str, required=True, help='Text file with GNSS folder and LIDAR file mapping')
    parser.add_argument('--lidar_dir', type=str, default='', help='Base directory for LIDAR files')
    parser.add_argument('--gnss_dir', type=str, default='', help='Base directory for GNSS files')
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

def read_data_files(gnss_vel_file, gnss_pos_file, lidar_file):
    print(f"Reading data files...")
    gnss_vel_data = pd.read_csv(gnss_vel_file)
    gnss_pos_data = pd.read_csv(gnss_pos_file)
    lidar_data = pd.read_csv(lidar_file)

    print(f"GNSS Velocity data: {gnss_vel_data.shape[0]} rows, {gnss_vel_data.shape[1]} columns")
    print(f"GNSS Position data: {gnss_pos_data.shape[0]} rows, {gnss_pos_data.shape[1]} columns")
    print(f"LIDAR data: {lidar_data.shape[0]} rows, {lidar_data.shape[1]} columns")

    return gnss_vel_data, gnss_pos_data, lidar_data

def preprocess_gnss_data(gnss_data, gnss_data_pos):
    gnss_data['velocity_ms'] = np.sqrt(
        gnss_data['vel[0]']**2 +
        gnss_data['vel[1]']**2 +
        gnss_data['vel[2]']**2
    )
    gnss_data['velocity_kmh'] = gnss_data['velocity_ms'] * 3.6

    gnss_start_time = gnss_data['timeOfWeekMs'].iloc[0]
    gnss_data['relative_time'] = (gnss_data['timeOfWeekMs'] - gnss_start_time) / 1000.0
    gnss_data_pos['relative_time'] = (gnss_data_pos['timeOfWeekMs'] - gnss_start_time) / 1000.0

    gnss_data['original_timestamp'] = gnss_data['timeOfWeekMs'] / 1000.0
    gnss_data_pos['original_timestamp'] = gnss_data_pos['timeOfWeekMs'] / 1000.0

    return gnss_data, gnss_data_pos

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
                             threshold=0.3, min_duration=2.0):
    print(f"Detecting stationary segments (threshold = {threshold} m/s, minimum duration = {min_duration} seconds)...")
    is_stationary = data[velocity_col] < threshold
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

    stationary_periods = []
    for start_idx, end_idx in zip(start_indices, end_indices):
        start_time = data[time_col].iloc[start_idx]
        end_time = data[time_col].iloc[end_idx-1]
        duration = end_time - start_time

        if duration >= min_duration:
            stationary_periods.append({
                'start_idx': start_idx,
                'end_idx': end_idx,
                'start_time': start_time,
                'end_time': end_time,
                'duration': duration,
                'mean_velocity': data[velocity_col].iloc[start_idx:end_idx].mean()
            })

    print(f"Detected {len(stationary_periods)} qualifying stationary segments")
    return stationary_periods

def match_stationary_periods(gnss_periods, lidar_periods, max_time_diff=30.0):
    if not gnss_periods or not lidar_periods:
        print("Warning: One or more sensors have no detected stationary segments, cannot match based on stationary segments")
        return None

    print("\nMatching stationary segments...")
    offsets = []

    for gnss_period in gnss_periods:
        for lidar_period in lidar_periods:
            gnss_mid = (gnss_period['start_time'] + gnss_period['end_time']) / 2
            lidar_mid = (lidar_period['start_time'] + lidar_period['end_time']) / 2
            offset = gnss_mid - lidar_mid

            if abs(offset) <= max_time_diff:
                duration_similarity = min(gnss_period['duration'], lidar_period['duration']) / \
                                     max(gnss_period['duration'], lidar_period['duration'])
                velocity_similarity = 1.0 - abs(gnss_period['mean_velocity'] - lidar_period['mean_velocity']) / \
                                     max(0.1, max(gnss_period['mean_velocity'], lidar_period['mean_velocity']))
                match_score = duration_similarity * 0.7 + velocity_similarity * 0.3

                offsets.append({
                    'offset': offset,
                    'gnss_period': gnss_period,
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
            gnss_period = match['gnss_period']
            lidar_period = match['lidar_period']
            print(f"  - GNSS stationary segment: {gnss_period['start_time']:.1f}s - {gnss_period['end_time']:.1f}s "
                  f"(duration {gnss_period['duration']:.1f}s, average velocity {gnss_period['mean_velocity']:.2f}m/s)")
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

def xcorr_based_sync(gnss_times, gnss_velocities, lidar_times, lidar_velocities,
                     sample_rate=10, max_lag_seconds=30):
    print("\nCalculating time offset using cross-correlation method...")
    min_len = min(len(gnss_velocities), len(lidar_velocities))
    window_size = min(min_len, int(30 * sample_rate))

    gnss_vel_norm = (gnss_velocities[:window_size] - np.mean(gnss_velocities[:window_size])) / np.std(gnss_velocities[:window_size])
    lidar_vel_norm = (lidar_velocities[:window_size] - np.mean(lidar_velocities[:window_size])) / np.std(lidar_velocities[:window_size])

    max_lag_samples = min(window_size, int(max_lag_seconds * sample_rate))
    correlation = signal.correlate(gnss_vel_norm, lidar_vel_norm, mode='full')
    lags = signal.correlation_lags(len(gnss_vel_norm), len(lidar_vel_norm), mode='full')

    valid_indices = (lags >= -max_lag_samples) & (lags <= max_lag_samples)
    valid_lags = lags[valid_indices]
    valid_correlation = correlation[valid_indices]

    best_lag_idx = np.argmax(valid_correlation)
    best_lag = valid_lags[best_lag_idx]
    time_offset = best_lag / sample_rate

    print(f"Cross-correlation best time offset: {time_offset:.2f} seconds (lag = {best_lag} samples, correlation coefficient = {valid_correlation[best_lag_idx]:.4f})")
    return time_offset

def apply_time_offset(gnss_data, gnss_data_pos, lidar_data, time_offset):
    gnss_aligned = gnss_data.copy()
    gnss_pos_aligned = gnss_data_pos.copy()
    lidar_aligned = lidar_data.copy()

    gnss_aligned['original_time'] = gnss_aligned['relative_time'].copy()
    gnss_pos_aligned['original_time'] = gnss_pos_aligned['relative_time'].copy()
    lidar_aligned['original_time'] = lidar_aligned['relative_time'].copy()

    gnss_aligned['synced_time'] = gnss_aligned['relative_time'] - time_offset
    gnss_pos_aligned['synced_time'] = gnss_pos_aligned['relative_time'] - time_offset
    lidar_aligned['synced_time'] = lidar_aligned['relative_time']

    return gnss_aligned, gnss_pos_aligned, lidar_aligned

def trim_synchronized_data(gnss_data, gnss_pos, lidar_data):
    gnss_min = gnss_data['synced_time'].min()
    gnss_max = gnss_data['synced_time'].max()
    lidar_min = lidar_data['synced_time'].min()
    lidar_max = lidar_data['synced_time'].max()

    common_start = max(gnss_min, lidar_min)
    common_end = min(gnss_max, lidar_max)

    print(f"\nCommon time range after synchronization: {common_start:.2f} to {common_end:.2f} seconds")

    gnss_trimmed = gnss_data[(gnss_data['synced_time'] >= common_start) &
                             (gnss_data['synced_time'] <= common_end)].copy()
    gnss_pos_trimmed = gnss_pos[(gnss_pos['synced_time'] >= common_start) &
                             (gnss_pos['synced_time'] <= common_end)].copy()
    lidar_trimmed = lidar_data[(lidar_data['synced_time'] >= common_start) &
                              (lidar_data['synced_time'] <= common_end)].copy()

    print(f"Trimmed GNSS velocity data: {gnss_trimmed.shape[0]} rows (originally {gnss_data.shape[0]} rows)")
    print(f"Trimmed GNSS position data: {gnss_pos_trimmed.shape[0]} rows (originally {gnss_pos.shape[0]} rows)")
    print(f"Trimmed LIDAR data: {lidar_trimmed.shape[0]} rows (originally {lidar_data.shape[0]} rows)")

    return gnss_trimmed, gnss_pos_trimmed, lidar_trimmed, common_start, common_end

def evaluate_sync_quality(gnss_synced, lidar_synced):
    common_times = np.linspace(
        max(gnss_synced['synced_time'].min(), lidar_synced['synced_time'].min()),
        min(gnss_synced['synced_time'].max(), lidar_synced['synced_time'].max()),
        1000
    )

    gnss_interp = interp1d(gnss_synced['synced_time'], gnss_synced['velocity_filtered'],
                          kind='linear', bounds_error=False, fill_value='extrapolate')
    lidar_interp = interp1d(lidar_synced['synced_time'], lidar_synced['velocity_filtered'],
                           kind='linear', bounds_error=False, fill_value='extrapolate')

    gnss_resampled = gnss_interp(common_times)
    lidar_resampled = lidar_interp(common_times)

    correlation = np.corrcoef(gnss_resampled, lidar_resampled)[0, 1]
    mse = mean_squared_error(gnss_resampled, lidar_resampled)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(gnss_resampled - lidar_resampled))

    stationary_threshold = 0.5
    stationary_indices = (gnss_resampled < stationary_threshold) & (lidar_resampled < stationary_threshold)

    stationary_correlation = np.nan
    stationary_mse = np.nan

    if np.sum(stationary_indices) > 10:
        stationary_correlation = np.corrcoef(
            gnss_resampled[stationary_indices],
            lidar_resampled[stationary_indices]
        )[0, 1]
        stationary_mse = mean_squared_error(
            gnss_resampled[stationary_indices],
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

def get_absolute_time_bounds(gnss_synced, lidar_synced):
    gnss_start_idx = gnss_synced['synced_time'].idxmin()
    gnss_end_idx = gnss_synced['synced_time'].idxmax()
    gnss_start_timestamp = gnss_synced.loc[gnss_start_idx, 'original_timestamp']
    gnss_end_timestamp = gnss_synced.loc[gnss_end_idx, 'original_timestamp']

    lidar_start_idx = lidar_synced['synced_time'].idxmin()
    lidar_end_idx = lidar_synced['synced_time'].idxmax()
    lidar_start_timestamp = lidar_synced.loc[lidar_start_idx, 'original_timestamp']
    lidar_end_timestamp = lidar_synced.loc[lidar_end_idx, 'original_timestamp']

    return {
        'gnss_start': gnss_start_timestamp,
        'gnss_end': gnss_end_timestamp,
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

def visualize_results(gnss_synced, lidar_synced, output_dir):
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 1, 1)
    plt.plot(gnss_synced['synced_time'], gnss_synced['velocity_ms'], 'b-', alpha=0.5, label='GNSS Velocity')
    plt.plot(lidar_synced['synced_time'], lidar_synced['velocity_ms'], 'r-', alpha=0.5, label='LiDAR Velocity')
    plt.xlabel('Synchronized Time (s)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Synchronized Velocity Data')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(gnss_synced['synced_time'], gnss_synced['velocity_filtered'], 'b-', label='GNSS Filtered')
    plt.plot(lidar_synced['synced_time'], lidar_synced['velocity_filtered'], 'r-', label='LiDAR Filtered')
    plt.xlabel('Synchronized Time (s)')
    plt.ylabel('Filtered Velocity (m/s)')
    plt.title('Filtered Synchronized Velocity Data')
    plt.legend()
    plt.grid(True)

    # If rotation data is available, add a third plot
    if 'rotation_z_deg' in lidar_synced.columns:
        plt.figure(figsize=(15, 5))
        plt.plot(lidar_synced['synced_time'], lidar_synced['rotation_z_deg'], 'g-', label='Yaw (Z)')
        if 'rotation_x_deg' in lidar_synced.columns and 'rotation_y_deg' in lidar_synced.columns:
            plt.plot(lidar_synced['synced_time'], lidar_synced['rotation_x_deg'], 'r-', alpha=0.5, label='Roll (X)')
            plt.plot(lidar_synced['synced_time'], lidar_synced['rotation_y_deg'], 'b-', alpha=0.5, label='Pitch (Y)')
        plt.xlabel('Synchronized Time (s)')
        plt.ylabel('Rotation (degrees)')
        plt.title('LiDAR Rotation Data')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'rotation_visualization.png'))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'velocity_sync_visualization.png'))
    print(f"Visualization saved to {os.path.join(output_dir, 'velocity_sync_visualization.png')}")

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
                    gnss_folder = parts[0]
                    lidar_file = parts[1]
                    mapping.append((gnss_folder, lidar_file))
    except Exception as e:
        print(f"Error reading mapping file: {e}")

    return mapping

def process_file_pair(gnss_folder, lidar_file, base_dirs, output_dir, stationary_threshold, min_stationary_duration):
    gnss_dir = base_dirs['gnss']
    lidar_dir = base_dirs['lidar']

    # Create subfolder in output directory
    pair_output_dir = os.path.join(output_dir, f"{gnss_folder}_{os.path.basename(lidar_file)}")
    os.makedirs(pair_output_dir, exist_ok=True)

    # Construct file paths
    gnss_vel_path = os.path.join(gnss_dir, gnss_folder, f"LOG_SN62417_{gnss_folder}_0001_DID_GPS1_VEL.csv")
    gnss_pos_path = os.path.join(gnss_dir, gnss_folder, f"LOG_SN62417_{gnss_folder}_0001_DID_GPS1_POS.csv")
    lidar_csv_path = os.path.join(lidar_dir, f"{lidar_file}_velocity_data.csv")
    lidar_pcap_path = os.path.join(lidar_dir, f"{lidar_file}")

    print(f"\n{'='*80}")
    print(f"Processing pair: {gnss_folder} - {lidar_file}")
    print(f"{'='*80}")
    print(f"GNSS Velocity: {gnss_vel_path}")
    print(f"GNSS Position: {gnss_pos_path}")
    print(f"LIDAR CSV: {lidar_csv_path}")
    print(f"LIDAR PCAP: {lidar_pcap_path}")
    print(f"Output directory: {pair_output_dir}")

    # Check if files exist
    if not os.path.exists(gnss_vel_path):
        print(f"ERROR: GNSS velocity file not found: {gnss_vel_path}")
        return False
    if not os.path.exists(gnss_pos_path):
        print(f"ERROR: GNSS position file not found: {gnss_pos_path}")
        return False
    if not os.path.exists(lidar_csv_path):
        print(f"ERROR: LIDAR CSV file not found: {lidar_csv_path}")
        return False

    try:
        # 1. Read data files
        gnss_data, gnss_data_pos, lidar_data = read_data_files(gnss_vel_path, gnss_pos_path, lidar_csv_path)

        # 2. Data preprocessing
        gnss_data, gnss_data_pos = preprocess_gnss_data(gnss_data, gnss_data_pos)
        lidar_data = preprocess_lidar_data(lidar_data)

        # 3. Outlier filtering
        gnss_filtered = filter_outliers(gnss_data, 'velocity_ms', window_size=5)
        lidar_filtered = filter_outliers(lidar_data, 'velocity_ms', window_size=5)

        # 4. Detect stationary segments
        gnss_stationary_periods = detect_stationary_periods(
            gnss_filtered, threshold=stationary_threshold,
            min_duration=min_stationary_duration
        )
        lidar_stationary_periods = detect_stationary_periods(
            lidar_filtered, threshold=stationary_threshold,
            min_duration=min_stationary_duration
        )

        # 5. Calculate time offset based on stationary segment matching
        stationary_offset = match_stationary_periods(gnss_stationary_periods, lidar_stationary_periods)

        # 6. Verify time offset using cross-correlation method
        target_rate = 10  # Hz
        print(f"\nResampling data to {target_rate} Hz...")

        gnss_times, gnss_velocities = resample_data(
            gnss_filtered['relative_time'].values,
            gnss_filtered['velocity_filtered'].values,
            gnss_filtered['relative_time'].min(),
            gnss_filtered['relative_time'].max(),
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
            gnss_times, gnss_velocities,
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
        gnss_aligned, gnss_pos_aligned, lidar_aligned = apply_time_offset(
            gnss_filtered, gnss_data_pos, lidar_filtered, time_offset
        )

        # 9. Trim datasets to common time range
        gnss_synced, gnss_pos_synced, lidar_synced, common_start, common_end = trim_synchronized_data(
            gnss_aligned, gnss_pos_aligned, lidar_aligned
        )

        # 10. Evaluate synchronization quality
        sync_quality = evaluate_sync_quality(gnss_synced, lidar_synced)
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
        absolute_times = get_absolute_time_bounds(gnss_synced, lidar_synced)
        print("\nAbsolute time bounds for synchronized data:")
        print(f"  GNSS: {absolute_times['gnss_start']:.4f} - {absolute_times['gnss_end']:.4f}")
        print(f"  LIDAR: {absolute_times['lidar_start']:.4f} - {absolute_times['lidar_end']:.4f}")

        # 12. Save synchronized CSV data
        gnss_vel_output_path = os.path.join(pair_output_dir, f'{gnss_folder}_gnss_Vel_synchronized.csv')
        gnss_pos_output_path = os.path.join(pair_output_dir, f'{gnss_folder}_gnss_Pos_synchronized.csv')
        lidar_output_path = os.path.join(pair_output_dir, f'{lidar_file}_lidar_synchronized.csv')
        gnss_synced.to_csv(gnss_vel_output_path, index=False)
        gnss_pos_synced.to_csv(gnss_pos_output_path, index=False)
        lidar_synced.to_csv(lidar_output_path, index=False)

        print(f"\nSynchronized data saved to:")
        print(f"  - {gnss_vel_output_path}")
        print(f"  - {gnss_pos_output_path}")
        print(f"  - {lidar_output_path}")

        # 13. Trim PCAP file
        pcap_input = lidar_pcap_path + ".pcap"
        pcap_output = os.path.join(pair_output_dir, f"{lidar_file}_synced.pcap")
        json_input = lidar_pcap_path + ".json"
        json_output = os.path.join(pair_output_dir, f"{lidar_file}_synced.json")

        # Use LIDAR timestamps for PCAP trimming as they're likely in the same timebase
        start_time = absolute_times['lidar_start']
        end_time = absolute_times['lidar_end']

        if os.path.exists(pcap_input):
            trimmed_packets = trim_pcap_with_scapy(pcap_input, pcap_output, start_time, end_time)
            print(f"PCAP file trimmed and saved to: {pcap_output}")

            # Copy the JSON metadata file to output directory
            if os.path.exists(json_input):
                import shutil
                shutil.copy2(json_input, json_output)
                print(f"JSON metadata copied to: {json_output}")
            else:
                print(f"Warning: JSON metadata file {json_input} not found")
        else:
            print(f"Warning: PCAP file {pcap_input} not found. Skipping PCAP trimming.")

        # 14. Visualize results
        visualize_results(gnss_synced, lidar_synced, pair_output_dir)

        print(f"\nSynchronization and trimming complete for {gnss_folder} - {lidar_file}")
        return True

    except Exception as e:
        import traceback
        print(f"Error processing {gnss_folder} - {lidar_file}: {e}")
        traceback.print_exc()
        return False

def main():
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)

    base_dirs = {
        'gnss': args.gnss_dir,
        'lidar': args.lidar_dir
    }

    # Read the mapping file
    mapping = read_mapping_file(args.mapping_file)

    if not mapping:
        print("No valid mappings found in the file.")
        return

    print(f"Found {len(mapping)} file pairs to process")

    # Process raw LiDAR data if needed
    if args.process_pcap:
        print("\nProcessing raw LiDAR PCAP files to extract velocity data...")
        for gnss_folder, lidar_file in mapping:
            print(f"\nGenerating velocity data from: {lidar_file}")
            lidar_path = os.path.join(args.lidar_dir, lidar_file)
            if os.path.exists(f"{lidar_path}.pcap") and os.path.exists(f"{lidar_path}.json"):
                velocity_df = estimate_velocity_from_lidar(lidar_path)
                if velocity_df.empty:
                    print(f"Failed to extract velocity data from {lidar_file}")
            else:
                print(f"Required files for {lidar_file} not found. Need both .pcap and .json")

    # Process each file pair for synchronization
    successful = 0
    failed = 0

    for i, (gnss_folder, lidar_file) in enumerate(mapping):
        print(f"\nProcessing pair {i+1}/{len(mapping)}: {gnss_folder} - {lidar_file}")

        result = process_file_pair(
            gnss_folder,
            lidar_file,
            base_dirs,
            args.output_dir,
            args.stationary_threshold,
            args.min_stationary_duration
        )

        if result:
            successful += 1
        else:
            failed += 1

    print(f"\n\nProcessing complete: {successful} successful, {failed} failed out of {len(mapping)} total pairs")

if __name__ == "__main__":
    main()
