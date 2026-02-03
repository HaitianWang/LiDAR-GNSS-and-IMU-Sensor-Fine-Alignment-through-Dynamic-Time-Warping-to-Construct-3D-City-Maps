import os
import numpy as np
from pathlib import Path
import open3d as o3d
from kiss_icp import KissICP
from kiss_icp.config import KISSConfig
from kiss_icp.datasets import generic_dataset
import argparse

def load_ply_file(file_path):
    pcd = o3d.io.read_point_cloud(str(file_path))
    points = np.asarray(pcd.points)
    return points

def get_ply_files(directory):
    ply_files = sorted(Path(directory).glob("*.ply"))
    return ply_files

def setup_kiss_icp_config():
    config = KISSConfig()
    
    config.data.max_range = 100.0
    config.data.min_range = 1.0
    config.data.deskew = False
    config.data.preprocess = True
    
    config.mapping.voxel_size = 0.5
    config.mapping.max_range = 100.0
    config.mapping.min_range = 1.0
    
    config.adaptive_threshold.initial_threshold = 2.0
    config.adaptive_threshold.min_motion_th = 0.1
    
    config.correspondence_threshold = 0.5
    config.max_num_iterations = 500
    config.convergence_criterion = 0.0001
    config.max_num_threads = 0
    
    return config

def process_point_cloud_sequence(ply_directory, output_directory=None):
    ply_files = get_ply_files(ply_directory)
    
    if len(ply_files) == 0:
        print("No PLY files found in directory")
        return
    
    print(f"Found {len(ply_files)} PLY files")
    print("Starting sequential registration without initial trajectory")
    
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    
    config = setup_kiss_icp_config()
    odometry = KissICP(config=config)
    
    poses = []
    registered_clouds = []
    timestamps = []
    
    for i, ply_file in enumerate(ply_files):
        print(f"Processing {i+1}/{len(ply_files)}: {ply_file.name}")
        
        try:
            points = load_ply_file(ply_file)
            
            if points.shape[0] == 0:
                print(f"Warning: Empty point cloud in {ply_file.name}")
                continue
            
            timestamp = float(i)
            timestamps.append(timestamp)
            
            pose = odometry.register_frame(points, timestamp)
            poses.append(pose)
            
            print(f"Frame {i}: Translation [{pose[0,3]:.3f}, {pose[1,3]:.3f}, {pose[2,3]:.3f}]")
            
            if output_directory:
                registered_pcd = o3d.geometry.PointCloud()
                transformed_points = (pose[:3, :3] @ points.T + pose[:3, 3:4]).T
                registered_pcd.points = o3d.utility.Vector3dVector(transformed_points)
                
                output_file = os.path.join(output_directory, f"registered_{ply_file.name}")
                o3d.io.write_point_cloud(output_file, registered_pcd)
            
            registered_clouds.append(points)
            
        except Exception as e:
            print(f"Error processing {ply_file.name}: {str(e)}")
            continue
    
    print(f"Successfully processed {len(poses)} point clouds")
    print(f"Total trajectory length: {len(poses)} poses")
    return poses, registered_clouds, timestamps

def save_trajectory(poses, output_file):
    trajectory = np.array(poses)
    np.save(output_file, trajectory)
    print(f"Trajectory saved to {output_file}")
    
    with open(output_file.replace('.npy', '.txt'), 'w') as f:
        for i, pose in enumerate(poses):
            f.write(f"Frame {i}: ")
            f.write(" ".join([f"{x:.6f}" for x in pose.flatten()]))
            f.write("\n")

def create_global_map(registered_clouds, poses, output_file=None):
    global_map = []
    
    for i, (points, pose) in enumerate(zip(registered_clouds, poses)):
        transformed_points = (pose[:3, :3] @ points.T + pose[:3, 3:4]).T
        global_map.append(transformed_points)
    
    global_map = np.vstack(global_map)
    
    if output_file:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(global_map)
        o3d.io.write_point_cloud(output_file, pcd)
        print(f"Global map saved to {output_file}")
    
    return global_map

def main():
    parser = argparse.ArgumentParser(description='KISS-ICP registration for PLY point clouds')
    parser.add_argument('input_dir', help='Directory containing PLY files')
    parser.add_argument('--output_dir', help='Output directory for registered point clouds')
    parser.add_argument('--trajectory_file', default='trajectory.npy', help='Output trajectory file')
    parser.add_argument('--global_map_file', default='global_map.ply', help='Output global map file')
    
    args = parser.parse_args()
    
    print("Starting KISS-ICP registration for outdoor vehicle scanning data")
    print("Processing PLY sequence without initial trajectory")
    print(f"Input directory: {args.input_dir}")
    
    poses, registered_clouds, timestamps = process_point_cloud_sequence(
        args.input_dir, 
        args.output_dir
    )
    
    if poses:
        save_trajectory(poses, args.trajectory_file)
        
        global_map = create_global_map(
            registered_clouds, 
            poses, 
            args.global_map_file
        )
        
        print(f"Registration completed successfully!")
        print(f"Total frames processed: {len(poses)}")
        print(f"Global map contains {global_map.shape[0]} points")
        print(f"Estimated trajectory saved to {args.trajectory_file}")
    else:
        print("No point clouds were successfully processed")

if __name__ == "__main__":
    main()