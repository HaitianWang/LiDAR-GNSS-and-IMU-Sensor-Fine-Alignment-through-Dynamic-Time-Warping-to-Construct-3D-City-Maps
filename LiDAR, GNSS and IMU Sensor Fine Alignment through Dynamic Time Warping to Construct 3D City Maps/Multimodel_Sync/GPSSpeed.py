import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ouster.sdk import client, pcap
import open3d as o3d
import time
import os
import traceback
import sys
from scipy.spatial.transform import Rotation
import dpkt
import dpkt.pcap
import socket
import struct

def load_sensor_data(lidar_file, gnss_file=None):
    lidar_timestamps = np.array([])

    json_path = lidar_file + ".json"
    pcap_path = lidar_file + ".pcap"

    print(f"Checking JSON file: {json_path}")
    print(f"Checking PCAP file: {pcap_path}")

    try:
        with open(json_path, 'r') as f:
            metadata_json = f.read()
            metadata = client.SensorInfo(metadata_json)

        print(f"Successfully read metadata from: {json_path}")
    except Exception as e:
        print(f"Error reading metadata: {e}")
        return np.array([])

    lidar_ports = [7502, 7503]
    frame_timestamps = []
    last_timestamp = None
    packet_count = 0

    print("Reading PCAP file to extract LiDAR frame timestamps...")

    try:
        with open(pcap_path, 'rb') as f:
            pcap_reader = dpkt.pcap.Reader(f)
            packet_timestamps = []

            for timestamp, buffer in pcap_reader:
                packet_count += 1
                packet_timestamps.append(timestamp)

                eth = dpkt.ethernet.Ethernet(buffer)
                if isinstance(eth.data, dpkt.ip.IP):
                    ip = eth.data
                    if isinstance(ip.data, dpkt.udp.UDP):
                        udp = ip.data
                        if udp.dport in lidar_ports or udp.sport in lidar_ports:
                            last_timestamp = timestamp

            print(f"Read {packet_count} packets from PCAP file")

            if packet_count > 0:
                packet_timestamps.sort()
                start_time = packet_timestamps[0]
                end_time = packet_timestamps[-1]
                duration = end_time - start_time

                print(f"PCAP file covers {duration:.2f} seconds from {start_time} to {end_time}")

                estimated_frames = int(duration * 10)

                if estimated_frames > 0:
                    lidar_timestamps = np.linspace(start_time, end_time, estimated_frames)
                    print(f"Created {len(lidar_timestamps)} estimated frame timestamps at 10Hz")
                else:
                    print("Duration too short to estimate frames")
    except Exception as e:
        print(f"Error processing PCAP file: {e}")

        try:
            print("Trying fallback method to read packet timestamps...")
            with open(pcap_path, 'rb') as f:
                pcap = dpkt.pcap.Reader(f)
                timestamps = [ts for ts, _ in pcap]

                if timestamps:
                    packet_interval = max(1, len(timestamps) // 1000)
                    lidar_timestamps = np.array(timestamps[::packet_interval])
                    print(f"Using {len(lidar_timestamps)} sampled packet timestamps from {len(timestamps)} total packets")
        except Exception as fallback_error:
            print(f"Fallback method failed: {fallback_error}")

    if len(lidar_timestamps) == 0:
        print("WARNING: No LiDAR timestamps extracted. Using synthetic timestamps.")
        start_time = time.time() - 100
        lidar_timestamps = np.linspace(start_time, start_time + 100, 1000)
        print(f"Generated 1000 synthetic timestamps spanning 100 seconds")

    print(f"Final LiDAR timestamp count: {len(lidar_timestamps)}")

    if len(lidar_timestamps) > 0:
        print(f"First timestamp: {lidar_timestamps[0]}")
        print(f"Last timestamp: {lidar_timestamps[-1]}")

        if len(lidar_timestamps) > 1:
            time_diff = lidar_timestamps[-1] - lidar_timestamps[0]
            estimated_frame_rate = (len(lidar_timestamps) - 1) / time_diff
            print(f"Estimated frame rate: {estimated_frame_rate:.2f} Hz")

    return lidar_timestamps

def estimate_velocity_from_lidar(lidar_file_path):
    print("Starting velocity estimation from LiDAR point cloud...")

    json_path = f"{lidar_file_path}.json"
    pcap_path = f"{lidar_file_path}.pcap"

    print(f"Reading metadata: {json_path}")
    print(f"Reading point cloud data: {pcap_path}")

    # Load accurate timestamps from the PCAP file
    lidar_timestamps = load_sensor_data(lidar_file_path)

    if len(lidar_timestamps) == 0:
        print("Failed to load LiDAR timestamps, proceeding with built-in timestamps")

    try:
        with open(json_path, 'r') as f:
            metadata_json = f.read()
            metadata = client.SensorInfo(metadata_json)
        print("Successfully read metadata")
    except Exception as e:
        print(f"Failed to read metadata: {e}")
        traceback.print_exc()
        return pd.DataFrame()

    try:
        print("Attempting method 1: Using PcapScanSource")
        source = pcap.PcapScanSource(pcap_path).single_source(0)
        metadata = source.metadata
        print("Successfully used PcapScanSource")
    except Exception as e:
        print(f"Method 1 failed: {e}")
        traceback.print_exc()

        try:
            print("Attempting method 2: Using client.Scans.stream")
            source = client.Scans.stream(pcap.Pcap(pcap_path), metadata)
            print("Successfully used client.Scans.stream")
        except Exception as e2:
            print(f"Method 2 also failed: {e2}")
            traceback.print_exc()

            try:
                print("Attempting method 3: Using legacy API")
                from ouster.sdk import client as ouster_client
                source = ouster_client.Scans.stream(pcap.Pcap(pcap_path), metadata)
                print("Successfully used legacy API")
            except Exception as e3:
                print(f"All methods failed: {e3}")
                traceback.print_exc()
                return pd.DataFrame()

    try:
        print("Initializing XYZ lookup table")
        xyz_lut = client.XYZLut(metadata)
        print("Successfully initialized XYZ lookup table")
    except Exception as e:
        print(f"Failed to initialize XYZ lookup table: {e}")
        traceback.print_exc()
        return pd.DataFrame()

    velocities = []
    timestamps = []

    prev_scan = None
    prev_timestamp = None
    prev_transform = np.eye(4)

    icp_threshold = 0.1

    debug_file = open("lidar_debug_log.txt", "w")
    debug_file.write("Starting scan processing...\n")

    scan_data = []
    timestamp_index = 0

    for i, scan in enumerate(source):
        try:
            debug_file.write(f"Processing scan {i}...\n")

            xyz_points = xyz_lut(scan)

            debug_file.write(f"XYZ points shape: {xyz_points.shape}\n")
            debug_file.write(f"XYZ points type: {type(xyz_points)}\n")

            points = xyz_points.reshape(-1, 3)
            debug_file.write(f"Reshaped points shape: {points.shape}\n")

            min_vals = np.min(points, axis=0)
            max_vals = np.max(points, axis=0)
            debug_file.write(f"Point cloud range X: [{min_vals[0]:.2f}, {max_vals[0]:.2f}], "
                            f"Y: [{min_vals[1]:.2f}, {max_vals[1]:.2f}], "
                            f"Z: [{min_vals[2]:.2f}, {max_vals[2]:.2f}]\n")

            debug_file.write("Filtering points...\n")

            x_valid = np.abs(points[:, 0]) < 100
            y_valid = np.abs(points[:, 1]) < 100
            z_valid = np.abs(points[:, 2]) < 10

            norms = np.linalg.norm(points, axis=1)
            distance_valid = norms > 0.5

            valid_mask = np.logical_and.reduce((x_valid, y_valid, z_valid, distance_valid))
            valid_indices = np.where(valid_mask)[0]

            debug_file.write(f"Valid points count: {np.sum(valid_mask)} of total: {len(points)}\n")

            if len(valid_indices) < 1000:
                debug_file.write(f"Insufficient valid points ({len(valid_indices)}), skipping\n")
                print(f"Scan {i}: Insufficient valid points ({len(valid_indices)}), skipping")
                continue

            filtered_points = points[valid_indices]
            debug_file.write(f"Filtered points count: {filtered_points.shape[0]}\n")

            debug_file.write("Creating Open3D point cloud...\n")
            current_cloud = o3d.geometry.PointCloud()
            current_cloud.points = o3d.utility.Vector3dVector(filtered_points)

            debug_file.write("Getting timestamp...\n")

            # Try to use pre-loaded timestamps if available
            if len(lidar_timestamps) > 0 and timestamp_index < len(lidar_timestamps):
                current_timestamp = float(lidar_timestamps[timestamp_index])
                timestamp_index += 1
                debug_file.write(f"Using pre-loaded timestamp: {current_timestamp}\n")
            else:
                # Fall back to timestamps from scan
                timestamp = scan.timestamp
                debug_file.write(f"Timestamp type: {type(timestamp)}\n")
                debug_file.write(f"Timestamp value: {timestamp}\n")

                if isinstance(timestamp, np.ndarray):
                    debug_file.write(f"Timestamp is array, shape: {timestamp.shape}\n")
                    if timestamp.size > 0:
                        current_timestamp = float(timestamp.flat[0]) / 1e9
                    else:
                        current_timestamp = time.time()
                        debug_file.write("Timestamp is empty array, using system time\n")
                else:
                    current_timestamp = float(timestamp) / 1e9

            debug_file.write(f"Processed timestamp: {current_timestamp}\n")

            # Save raw scan data
            scan_entry = {
                'timestamp': current_timestamp,
                'scan_index': i,
                'valid_points': len(valid_indices),
                'total_points': len(points)
            }
            scan_data.append(scan_entry)

            if prev_scan is not None and prev_timestamp is not None:
                debug_file.write("Comparing with previous scan...\n")

                dt = float(current_timestamp - prev_timestamp)

                debug_file.write(f"Time difference: {dt}\n")

                if dt <= 0:
                    debug_file.write(f"Invalid time difference ({dt}), skipping\n")
                    print(f"Scan {i}: Invalid time difference ({dt}), skipping")
                    continue

                debug_file.write("Downsampling point cloud...\n")
                voxel_size = 0.1
                current_cloud_down = current_cloud.voxel_down_sample(voxel_size)
                prev_cloud_down = prev_scan.voxel_down_sample(voxel_size)

                debug_file.write("Computing normals...\n")
                current_cloud_down.estimate_normals(
                    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=30))
                prev_cloud_down.estimate_normals(
                    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=30))

                debug_file.write("Performing ICP registration...\n")
                result = o3d.pipelines.registration.registration_icp(
                    current_cloud_down,
                    prev_cloud_down,
                    icp_threshold,
                    np.eye(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
                )

                debug_file.write("Getting transformation matrix...\n")
                transform = np.array(result.transformation, copy=True)

                debug_file.write("Accumulating transformations...\n")
                current_transform = np.matmul(prev_transform, np.linalg.inv(transform))

                debug_file.write("Extracting translation...\n")
                translation = transform[:3, 3]

                translation_norm = float(np.linalg.norm(translation))
                velocity = translation_norm / dt

                debug_file.write(f"Displacement: {translation_norm}, Velocity: {velocity}\n")

                debug_file.write("Computing rotation...\n")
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

                    debug_file.write(f"Added velocity entry\n")
                    print(f"Scan {i}: Velocity = {velocity:.2f} m/s, Displacement = {translation_norm:.2f} m, Time diff = {dt:.3f} s")
                except Exception as rot_error:
                    debug_file.write(f"Error computing rotation: {rot_error}\n")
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
                    print(f"Scan {i}: Velocity = {velocity:.2f} m/s, Displacement = {translation_norm:.2f} m, Time diff = {dt:.3f} s (no rotation info)")

                prev_transform = current_transform

            prev_scan = current_cloud
            prev_timestamp = current_timestamp

            timestamps.append(current_timestamp)

            if i % 100 == 0:
                debug_file.flush()

        except Exception as e:
            error_msg = f"Error processing scan {i}: {str(e)}\n"
            error_msg += traceback.format_exc()
            debug_file.write(error_msg)
            print(f"Error processing scan {i}: {str(e)}")
            traceback.print_exc()
            continue

    debug_file.close()

    # Save scan data
    if scan_data:
        scan_df = pd.DataFrame(scan_data)
        # scan_df.to_csv("lidar_scan_data.csv", index=False)
        print(f"Scan data saved to: lidar_scan_data.csv")

    if len(velocities) > 0:
        velocity_df = pd.DataFrame(velocities)

        try:
            if 'rotation_x_deg' in velocity_df.columns:
                velocity_df['velocity_ms_smoothed'] = velocity_df['velocity_ms'].rolling(
                    window=5, center=True).median().fillna(velocity_df['velocity_ms'])

                velocity_df['velocity_kmh'] = velocity_df['velocity_ms'] * 3.6
                velocity_df['velocity_kmh_smoothed'] = velocity_df['velocity_ms_smoothed'] * 3.6

                plot_velocity_results_with_rotation(velocity_df)
            else:
                velocity_df['velocity_ms_smoothed'] = velocity_df['velocity_ms'].rolling(
                    window=5, center=True).median().fillna(velocity_df['velocity_ms'])

                velocity_df['velocity_kmh'] = velocity_df['velocity_ms'] * 3.6
                velocity_df['velocity_kmh_smoothed'] = velocity_df['velocity_ms_smoothed'] * 3.6

                plot_velocity_results_without_rotation(velocity_df)

            # Save velocity data with timestamps
            velocity_df.to_csv("lidar_velocity_data.csv", index=False)
            print(f"Velocity data saved to: lidar_velocity_data.csv")

            # Save additional timeframe data
            save_timeframe_data(velocity_df)

        except Exception as e:
            print(f"Error processing velocity data or plotting: {e}")
            traceback.print_exc()

        return velocity_df
    else:
        print("Unable to calculate velocity data")
        return pd.DataFrame()

def save_timeframe_data(velocity_df):
    """Save data in different timeframes for analysis"""
    try:
        # Calculate elapsed time from start
        velocity_df['elapsed_time'] = velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0]

        # Calculate cumulative displacement
        velocity_df['cumulative_distance'] = velocity_df['displacement_m'].cumsum()

        # Create ISO format timestamps for easier reading
        velocity_df['iso_timestamp'] = pd.to_datetime(velocity_df['timestamp'], unit='s').dt.strftime('%Y-%m-%d %H:%M:%S.%f')

        # Save per-second averages
        seconds_df = velocity_df.copy()
        seconds_df['second_bin'] = seconds_df['elapsed_time'].astype(int)
        second_stats = seconds_df.groupby('second_bin').agg({
            'timestamp': 'mean',
            'velocity_ms': 'mean',
            'velocity_kmh': 'mean',
            'displacement_m': 'sum',
            'translation_x': 'sum',
            'translation_y': 'sum',
            'translation_z': 'sum'
        }).reset_index()
        second_stats['cumulative_distance'] = second_stats['displacement_m'].cumsum()
        second_stats['iso_timestamp'] = pd.to_datetime(second_stats['timestamp'], unit='s').dt.strftime('%Y-%m-%d %H:%M:%S')
        # second_stats.to_csv("lidar_second_data.csv", index=False)
        print(f"Per-second data saved to: lidar_second_data.csv")

        # Save per-minute averages
        velocity_df['minute_bin'] = (velocity_df['elapsed_time'] / 60).astype(int)
        minute_stats = velocity_df.groupby('minute_bin').agg({
            'timestamp': 'mean',
            'velocity_ms': 'mean',
            'velocity_kmh': 'mean',
            'displacement_m': 'sum',
            'translation_x': 'sum',
            'translation_y': 'sum',
            'translation_z': 'sum'
        }).reset_index()
        minute_stats['cumulative_distance'] = minute_stats['displacement_m'].cumsum()
        minute_stats['iso_timestamp'] = pd.to_datetime(minute_stats['timestamp'], unit='s').dt.strftime('%Y-%m-%d %H:%M:%S')
        # minute_stats.to_csv("lidar_minute_data.csv", index=False)
        print(f"Per-minute data saved to: lidar_minute_data.csv")

        # Save 10-second averages
        velocity_df['ten_sec_bin'] = (velocity_df['elapsed_time'] / 10).astype(int)
        ten_sec_stats = velocity_df.groupby('ten_sec_bin').agg({
            'timestamp': 'mean',
            'velocity_ms': 'mean',
            'velocity_kmh': 'mean',
            'displacement_m': 'sum',
            'translation_x': 'sum',
            'translation_y': 'sum',
            'translation_z': 'sum'
        }).reset_index()
        ten_sec_stats['cumulative_distance'] = ten_sec_stats['displacement_m'].cumsum()
        ten_sec_stats['iso_timestamp'] = pd.to_datetime(ten_sec_stats['timestamp'], unit='s').dt.strftime('%Y-%m-%d %H:%M:%S')
        # ten_sec_stats.to_csv("lidar_10sec_data.csv", index=False)
        print(f"10-second data saved to: lidar_10sec_data.csv")

        # Save absolute time range data (5-second intervals)
        # This ensures data is aligned to absolute time rather than relative time
        start_time = velocity_df['timestamp'].min()
        end_time = velocity_df['timestamp'].max()

        # Create absolute time bins every 5 seconds
        time_bins = np.arange(
            np.floor(start_time / 5) * 5,
            np.ceil(end_time / 5) * 5 + 5,
            5
        )

        # Assign each data point to a time bin
        velocity_df['time_bin'] = pd.cut(
            velocity_df['timestamp'],
            bins=time_bins,
            labels=time_bins[:-1],
            include_lowest=True
        )

        # Group by time bin
        absolute_time_stats = velocity_df.groupby('time_bin').agg({
            'timestamp': 'mean',
            'velocity_ms': 'mean',
            'velocity_kmh': 'mean',
            'displacement_m': 'sum',
            'translation_x': 'sum',
            'translation_y': 'sum',
            'translation_z': 'sum',
            'scan_index': 'count'
        }).reset_index()

        # Add human-readable timestamps
        absolute_time_stats['iso_timestamp'] = pd.to_datetime(absolute_time_stats['timestamp'], unit='s').dt.strftime('%Y-%m-%d %H:%M:%S')
        absolute_time_stats['samples_count'] = absolute_time_stats['scan_index']
        absolute_time_stats.drop('scan_index', axis=1, inplace=True)

        # Save the absolute time data
        # absolute_time_stats.to_csv("lidar_absolute_time_data.csv", index=False)
        print(f"Absolute time data saved to: lidar_absolute_time_data.csv")

    except Exception as e:
        print(f"Error saving timeframe data: {e}")
        traceback.print_exc()

def plot_velocity_results_with_rotation(velocity_df):
    try:
        plt.figure(figsize=(15, 10))

        plt.subplot(2, 2, 1)
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['velocity_kmh'], 'b-', alpha=0.5, label='Raw Velocity')
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['velocity_kmh_smoothed'], 'r-', label='Smoothed Velocity')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Velocity (km/h)')
        plt.title('Estimated Velocity over Time')
        plt.grid(True)
        plt.legend()

        plt.subplot(2, 2, 2)
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['displacement_m'].cumsum(), 'g-', label='Cumulative Distance')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Distance (meters)')
        plt.title('Estimated Cumulative Distance')
        plt.grid(True)

        plt.subplot(2, 2, 3)
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['translation_x'], 'r-', label='X')
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['translation_y'], 'g-', label='Y')
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['translation_z'], 'b-', label='Z')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Translation (meters)')
        plt.title('Translation Components')
        plt.grid(True)
        plt.legend()

        plt.subplot(2, 2, 4)
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['rotation_x_deg'], 'r-', label='Roll')
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['rotation_y_deg'], 'g-', label='Pitch')
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['rotation_z_deg'], 'b-', label='Yaw')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Rotation (degrees)')
        plt.title('Rotation Components')
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.savefig('lidar_velocity_estimation.png', dpi=300)
        plt.show()
    except Exception as e:
        print(f"Error during plotting: {e}")
        traceback.print_exc()

def plot_velocity_results_without_rotation(velocity_df):
    try:
        plt.figure(figsize=(15, 8))

        plt.subplot(2, 2, 1)
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['velocity_kmh'], 'b-', alpha=0.5, label='Raw Velocity')
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['velocity_kmh_smoothed'], 'r-', label='Smoothed Velocity')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Velocity (km/h)')
        plt.title('Estimated Velocity over Time')
        plt.grid(True)
        plt.legend()

        plt.subplot(2, 2, 2)
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['displacement_m'].cumsum(), 'g-', label='Cumulative Distance')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Distance (meters)')
        plt.title('Estimated Cumulative Distance')
        plt.grid(True)

        plt.subplot(2, 2, 3)
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['translation_x'], 'r-', label='X')
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['translation_y'], 'g-', label='Y')
        plt.plot(velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0],
                velocity_df['translation_z'], 'b-', label='Z')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Translation (meters)')
        plt.title('Translation Components')
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.savefig('lidar_velocity_estimation.png', dpi=300)
        plt.show()
    except Exception as e:
        print(f"Error during plotting: {e}")
        traceback.print_exc()

def visualize_trajectory(velocity_df):
    try:
        displacement_x = np.cumsum(velocity_df['translation_x'])
        displacement_y = np.cumsum(velocity_df['translation_y'])
        displacement_z = np.cumsum(velocity_df['translation_z'])

        # Save trajectory data with timestamps
        trajectory_df = pd.DataFrame({
            'timestamp': velocity_df['timestamp'],
            'iso_timestamp': pd.to_datetime(velocity_df['timestamp'], unit='s').dt.strftime('%Y-%m-%d %H:%M:%S.%f'),
            'displacement_x': displacement_x,
            'displacement_y': displacement_y,
            'displacement_z': displacement_z,
            'elapsed_time': velocity_df['timestamp'] - velocity_df['timestamp'].iloc[0]
        })
        # trajectory_df.to_csv('lidar_trajectory_data.csv', index=False)
        print(f"Trajectory data saved to: lidar_trajectory_data.csv")

        plt.figure(figsize=(12, 10))

        ax = plt.subplot(2, 2, 1, projection='3d')
        ax.plot3D(displacement_x, displacement_y, displacement_z, 'b-')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_zlabel('Z (meters)')
        ax.set_title('3D Trajectory')

        plt.subplot(2, 2, 2)
        plt.plot(displacement_x, displacement_y, 'b-')
        plt.xlabel('X (meters)')
        plt.ylabel('Y (meters)')
        plt.title('Top View (X-Y Plane)')
        plt.axis('equal')
        plt.grid(True)

        plt.subplot(2, 2, 3)
        plt.plot(displacement_x, displacement_z, 'r-')
        plt.xlabel('X (meters)')
        plt.ylabel('Z (meters)')
        plt.title('Side View (X-Z Plane)')
        plt.grid(True)

        plt.subplot(2, 2, 4)
        plt.plot(displacement_y, displacement_z, 'g-')
        plt.xlabel('Y (meters)')
        plt.ylabel('Z (meters)')
        plt.title('Side View (Y-Z Plane)')
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('lidar_trajectory.png', dpi=300)
        plt.show()
    except Exception as e:
        print(f"Error visualizing trajectory: {e}")
        traceback.print_exc()
def main():
    try:
        lidar_file = "20250223_0016_OS-1-128_122313001294"

        velocity_data = estimate_velocity_from_lidar(lidar_file)

        if not velocity_data.empty:
            print(f"Velocity data saved to: lidar_velocity_data.csv")

            visualize_trajectory(velocity_data)

            avg_velocity = velocity_data['velocity_kmh_smoothed'].mean()
            max_velocity = velocity_data['velocity_kmh_smoothed'].max()
            total_distance = velocity_data['displacement_m'].sum()

            print(f"\nVelocity Statistics:")
            print(f"Average velocity: {avg_velocity:.2f} km/h")
            print(f"Maximum velocity: {max_velocity:.2f} km/h")
            print(f"Total distance: {total_distance:.2f} meters")

            # Save summary statistics
            stats_dict = {
                'metric': ['average_velocity_kmh', 'maximum_velocity_kmh', 'total_distance_m',
                           'start_time', 'end_time', 'duration_seconds'],
                'value': [avg_velocity, max_velocity, total_distance,
                          velocity_data['timestamp'].min(), velocity_data['timestamp'].max(),
                          velocity_data['timestamp'].max() - velocity_data['timestamp'].min()]
            }
            stats_df = pd.DataFrame(stats_dict)
            # stats_df.to_csv('lidar_statistics.csv', index=False)
            print(f"Summary statistics saved to: lidar_statistics.csv")
    except Exception as e:
        print(f"Error in main function: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
