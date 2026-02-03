import os
import sys
import json
import time
import numpy as np
import pandas as pd
import open3d as o3d
import folium
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
from scapy.all import rdpcap
from pyquaternion import Quaternion
import contextily as ctx
import geopandas as gpd
from shapely.geometry import Point
import threading
import queue
import tkinter as tk
from tkinter import ttk, filedialog
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import io
from concurrent.futures import ThreadPoolExecutor

class LidarMapVisualizer:
    def __init__(self, root=None):
        self.root = root
        self.pcap_file = None
        self.json_file = None
        self.csv_file = None
        self.lidar_data = None
        self.gps_data = None
        self.frames = []
        self.current_frame_idx = 0
        self.play_speed = 1.0
        self.is_playing = False
        self.data_queue = queue.Queue(maxsize=10)
        self.processing_thread = None
        self.vis = None
        self.map_plot = None
        self.map_canvas = None

        # Open3D 可视化设置
        self.point_cloud = o3d.geometry.PointCloud()
        self.coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=5.0)

        if self.root is not None:
            self.setup_gui()

    def setup_gui(self):
        """设置GUI界面"""
        self.root.title("LiDAR 点云与地图同步可视化")
        self.root.geometry("1200x800")

        # 创建主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 顶部控制区域
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=5)

        # 文件选择区域
        file_frame = ttk.LabelFrame(control_frame, text="文件选择")
        file_frame.pack(fill=tk.X, pady=5)

        # PCAP 文件选择
        ttk.Label(file_frame, text="PCAP文件:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.pcap_entry = ttk.Entry(file_frame, width=50)
        self.pcap_entry.grid(row=0, column=1, padx=5, pady=5, sticky=tk.W+tk.E)
        ttk.Button(file_frame, text="浏览", command=self.browse_pcap).grid(row=0, column=2, padx=5, pady=5)

        # JSON 文件选择
        ttk.Label(file_frame, text="GPS JSON文件:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.json_entry = ttk.Entry(file_frame, width=50)
        self.json_entry.grid(row=1, column=1, padx=5, pady=5, sticky=tk.W+tk.E)
        ttk.Button(file_frame, text="浏览", command=self.browse_json).grid(row=1, column=2, padx=5, pady=5)

        # CSV 文件选择
        ttk.Label(file_frame, text="点云CSV文件:").grid(row=2, column=0, padx=5, pady=5, sticky=tk.W)
        self.csv_entry = ttk.Entry(file_frame, width=50)
        self.csv_entry.grid(row=2, column=1, padx=5, pady=5, sticky=tk.W+tk.E)
        ttk.Button(file_frame, text="浏览", command=self.browse_csv).grid(row=2, column=2, padx=5, pady=5)

        # 加载数据按钮
        ttk.Button(file_frame, text="加载数据", command=self.load_data).grid(row=3, column=0, columnspan=3, padx=5, pady=5)

        # 播放控制区域
        playback_frame = ttk.LabelFrame(control_frame, text="播放控制")
        playback_frame.pack(fill=tk.X, pady=5)

        # 播放/暂停按钮
        self.play_button = ttk.Button(playback_frame, text="播放", command=self.toggle_play)
        self.play_button.grid(row=0, column=0, padx=5, pady=5)

        # 速度控制
        ttk.Label(playback_frame, text="播放速度:").grid(row=0, column=1, padx=5, pady=5)
        self.speed_var = tk.DoubleVar(value=1.0)
        speed_slider = ttk.Scale(playback_frame, from_=0.1, to=5.0, variable=self.speed_var, orient=tk.HORIZONTAL)
        speed_slider.grid(row=0, column=2, padx=5, pady=5, sticky=tk.W+tk.E)
        ttk.Label(playback_frame, textvariable=self.speed_var).grid(row=0, column=3, padx=5, pady=5)

        # 帧进度条
        self.progress_var = tk.IntVar(value=0)
        self.progress_bar = ttk.Scale(playback_frame, from_=0, to=100, variable=self.progress_var,
                                      orient=tk.HORIZONTAL, command=self.seek_frame)
        self.progress_bar.grid(row=1, column=0, columnspan=4, padx=5, pady=5, sticky=tk.W+tk.E)

        # 帧信息标签
        self.frame_info = ttk.Label(playback_frame, text="帧: 0/0")
        self.frame_info.grid(row=2, column=0, columnspan=4, padx=5, pady=5)

        # 可视化区域（左侧点云，右侧地图）
        vis_frame = ttk.Frame(main_frame)
        vis_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        # 左侧Open3D点云渲染（使用占位符）
        self.point_cloud_frame = ttk.LabelFrame(vis_frame, text="点云可视化")
        self.point_cloud_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        # 右侧地图渲染
        map_frame = ttk.LabelFrame(vis_frame, text="地图可视化")
        map_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        # 使用matplotlib创建地图图形
        self.map_fig = Figure(figsize=(5, 4), dpi=100)
        self.map_ax = self.map_fig.add_subplot(111)
        self.map_canvas = FigureCanvasTkAgg(self.map_fig, master=map_frame)
        self.map_canvas.draw()
        self.map_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 状态栏
        self.status_var = tk.StringVar(value="就绪")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM, pady=5)

        # 配置列的权重
        file_frame.columnconfigure(1, weight=1)
        playback_frame.columnconfigure(2, weight=1)

    def browse_pcap(self):
        """浏览并选择PCAP文件"""
        filename = filedialog.askopenfilename(filetypes=[("PCAP files", "*.pcap")])
        if filename:
            self.pcap_entry.delete(0, tk.END)
            self.pcap_entry.insert(0, filename)

    def browse_json(self):
        """浏览并选择JSON文件"""
        filename = filedialog.askopenfilename(filetypes=[("JSON files", "*.json")])
        if filename:
            self.json_entry.delete(0, tk.END)
            self.json_entry.insert(0, filename)

    def browse_csv(self):
        """浏览并选择CSV文件"""
        filename = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if filename:
            self.csv_entry.delete(0, tk.END)
            self.csv_entry.insert(0, filename)

    def load_data(self):
        """加载所有数据文件"""
        self.pcap_file = self.pcap_entry.get()
        self.json_file = self.json_entry.get()
        self.csv_file = self.csv_entry.get()

        if not (self.pcap_file and self.json_file and self.csv_file):
            self.status_var.set("错误: 请选择所有必要的文件")
            return

        self.status_var.set("正在加载数据...")

        # 在单独的线程中加载数据，避免GUI冻结
        threading.Thread(target=self._load_data_thread, daemon=True).start()

    def _load_data_thread(self):
        """在后台线程中加载数据"""
        try:
            # 加载点云数据
            self.load_pcap_data()

            # 加载GPS数据
            self.load_gps_data()

            # 加载CSV数据
            self.load_csv_data()

            # 同步数据
            self.sync_data()

            # 更新UI
            self.root.after(0, self._update_ui_after_load)

        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"加载错误: {str(e)}"))

    def _update_ui_after_load(self):
        """数据加载后更新UI"""
        if len(self.frames) > 0:
            self.progress_bar.configure(to=len(self.frames)-1)
            self.frame_info.configure(text=f"帧: 0/{len(self.frames)-1}")
            self.status_var.set(f"已加载 {len(self.frames)} 帧数据")

            # 初始化Open3D可视化
            self.init_open3d_visualization()

            # 显示第一帧
            self.display_frame(0)
        else:
            self.status_var.set("警告: 没有帧数据可加载")

    def load_pcap_data(self):
        """从PCAP文件加载点云数据"""
        try:
            # 使用Scapy读取pcap文件
            packets = rdpcap(self.pcap_file)

            # 提取时间戳和点云数据
            # 注意：这里需要根据您的PCAP文件格式进行适当修改
            pcap_frames = []
            for i, packet in enumerate(packets):
                # 假设每个数据包包含时间戳和LiDAR数据
                timestamp = float(packet.time)

                # 这里需要根据实际的包结构解析点云数据
                # 这只是一个示例，您需要根据实际的PCAP格式进行修改
                pcap_frames.append({
                    'timestamp': timestamp,
                    'packet_index': i,
                    'raw_data': packet
                })

            self.lidar_data = pcap_frames
            return True

        except Exception as e:
            print(f"加载PCAP文件时出错: {str(e)}")
            raise

    def load_gps_data(self):
        """从JSON文件加载GPS数据"""
        try:
            with open(self.json_file, 'r') as f:
                gps_data = json.load(f)

            # 提取时间戳和GPS信息
            # 假设JSON数据格式类似于：
            # [{"timestamp": 123456789.0, "lat": 39.123, "lon": 116.456, ...}, {...}]
            self.gps_data = gps_data
            return True

        except Exception as e:
            print(f"加载GPS JSON文件时出错: {str(e)}")
            raise

    def load_csv_data(self):
        """从CSV文件加载点云坐标数据"""
        try:
            # 加载点云坐标CSV
            self.csv_data = pd.read_csv(self.csv_file)
            return True

        except Exception as e:
            print(f"加载CSV文件时出错: {str(e)}")
            raise

    def sync_data(self):
        """同步LiDAR和GPS数据，创建帧列表"""
        try:
            # 这里要实现基于时间戳的数据同步
            # 为每一帧创建一个包含点云和对应GPS信息的数据结构

            frames = []

            # 如果CSV中有时间戳，可以直接用它来对齐数据
            # 这里假设CSV有帧ID或时间戳列，可以与GPS数据对应

            # 简单示例：假设CSV中每行代表一帧，有帧ID和时间戳
            if 'frame_id' in self.csv_data.columns and 'timestamp' in self.csv_data.columns:
                # 按帧分组
                grouped = self.csv_data.groupby('frame_id')

                for frame_id, group in grouped:
                    # 获取这一帧的时间戳
                    frame_timestamp = group['timestamp'].iloc[0]

                    # 找到最近的GPS数据
                    closest_gps = min(self.gps_data,
                                      key=lambda x: abs(x['timestamp'] - frame_timestamp))

                    # 找到对应的PCAP包
                    closest_pcap = min(self.lidar_data,
                                       key=lambda x: abs(x['timestamp'] - frame_timestamp))

                    # 创建帧数据
                    frame = {
                        'frame_id': frame_id,
                        'timestamp': frame_timestamp,
                        'points': group[['x', 'y', 'z', 'intensity']].values,
                        'gps': closest_gps,
                        'pcap_index': closest_pcap['packet_index']
                    }

                    frames.append(frame)
            else:
                # 假设每个数据包对应一帧点云和一个GPS位置
                # 这种情况下需要在实际应用中做更复杂的时间对齐

                # 模拟创建一些帧数据（在实际应用中应该基于时间戳对齐）
                num_frames = min(len(self.lidar_data), len(self.gps_data))

                for i in range(num_frames):
                    # 简单示例：每一帧使用一个随机的点云数据集
                    # 实际应用中，应该从PCAP解析点云或使用CSV中的对应数据
                    sample_points = self.csv_data.sample(n=1000)[['x', 'y', 'z']].values

                    frame = {
                        'frame_id': i,
                        'timestamp': self.lidar_data[i]['timestamp'],
                        'points': sample_points,
                        'gps': self.gps_data[i],
                        'pcap_index': self.lidar_data[i]['packet_index']
                    }

                    frames.append(frame)

            self.frames = sorted(frames, key=lambda x: x['timestamp'])
            print(f"总共同步了 {len(self.frames)} 帧数据")

        except Exception as e:
            print(f"同步数据时出错: {str(e)}")
            raise

    def init_open3d_visualization(self):
        """初始化Open3D可视化窗口"""
        if self.root is not None:
            # 对于GUI版本，我们需要在单独的线程中运行Open3D可视化
            threading.Thread(target=self._run_open3d_visualization, daemon=True).start()
        else:
            # 对于非GUI版本，直接在主线程中运行
            self._run_open3d_visualization()

    def _run_open3d_visualization(self):
        """运行Open3D可视化窗口"""
        try:
            self.vis = o3d.visualization.Visualizer()
            self.vis.create_window(window_name="LiDAR点云可视化", width=640, height=480)

            # 添加初始点云和坐标系
            self.vis.add_geometry(self.point_cloud)
            self.vis.add_geometry(self.coordinate_frame)

            # 设置视角
            self._set_default_camera_view()

            # 处理渲染循环
            is_done = False
            while not is_done:
                is_done = not self.vis.poll_events()
                self.vis.update_renderer()
                time.sleep(0.01)

        except Exception as e:
            print(f"Open3D可视化错误: {str(e)}")
            if self.root is not None:
                self.root.after(0, lambda: self.status_var.set(f"Open3D错误: {str(e)}"))

    def _set_default_camera_view(self):
        """设置默认的相机视角"""
        view_control = self.vis.get_view_control()
        view_control.set_zoom(0.8)
        view_control.set_front([0, 0, -1])
        view_control.set_lookat([0, 0, 0])
        view_control.set_up([0, -1, 0])

    def update_point_cloud(self, points, colors=None):
        """更新点云数据"""
        if self.vis is None or points.shape[0] == 0:
            return

        self.point_cloud.points = o3d.utility.Vector3dVector(points[:, :3])

        if colors is not None:
            self.point_cloud.colors = o3d.utility.Vector3dVector(colors)
        else:
            # 根据高度设置颜色
            colors = np.zeros((points.shape[0], 3))
            normalized_z = (points[:, 2] - np.min(points[:, 2])) / (np.max(points[:, 2]) - np.min(points[:, 2]) + 1e-8)
            for i in range(points.shape[0]):
                if normalized_z[i] < 0.33:
                    colors[i] = [0, 0, normalized_z[i] * 3]  # 蓝色
                elif normalized_z[i] < 0.66:
                    colors[i] = [0, (normalized_z[i] - 0.33) * 3, 0]  # 绿色
                else:
                    colors[i] = [(normalized_z[i] - 0.66) * 3, 0, 0]  # 红色

            self.point_cloud.colors = o3d.utility.Vector3dVector(colors)

    def update_map(self, lat, lon, heading=0):
        """更新地图显示"""
        if self.map_ax is None:
            return

        # 清除当前地图
        self.map_ax.clear()

        # 创建以当前位置为中心的地图
        gdf = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs="EPSG:4326")

        # 转换到墨卡托投影用于底图
        gdf = gdf.to_crs(epsg=3857)

        # 计算地图区域 (500m缓冲区)
        buffer_distance = 500  # 米
        bounds = gdf.geometry.buffer(buffer_distance).total_bounds

        # 绘制底图
        self.map_ax.set_xlim(bounds[0], bounds[2])
        self.map_ax.set_ylim(bounds[1], bounds[3])

        try:
            # 添加底图
            ctx.add_basemap(self.map_ax, crs=gdf.crs.to_string())

            # 添加当前位置标记
            self.map_ax.scatter(
                gdf.geometry.x, gdf.geometry.y,
                color='red', s=100, marker='^',
                transform=self.map_ax.transData
            )

            # 添加行进方向指示
            arrow_length = 100  # 箭头长度 (m)
            dx = arrow_length * np.sin(np.radians(heading))
            dy = arrow_length * np.cos(np.radians(heading))
            self.map_ax.arrow(
                gdf.geometry.x.iloc[0], gdf.geometry.y.iloc[0],
                dx, dy, head_width=20, head_length=30,
                fc='red', ec='red', transform=self.map_ax.transData
            )

            # 隐藏坐标轴
            self.map_ax.set_axis_off()

            # 更新画布
            if self.map_canvas is not None:
                self.map_canvas.draw()

        except Exception as e:
            print(f"更新地图时出错: {str(e)}")

    def display_frame(self, frame_idx):
        """显示指定索引的帧"""
        if not self.frames or frame_idx < 0 or frame_idx >= len(self.frames):
            return

        self.current_frame_idx = frame_idx
        frame = self.frames[frame_idx]

        # 更新点云
        self.update_point_cloud(frame['points'])

        # 更新地图
        lat = frame['gps']['lat']
        lon = frame['gps']['lon']
        heading = frame['gps'].get('heading', 0)  # 如果有航向信息
        self.update_map(lat, lon, heading)

        # 更新UI进度和信息
        if self.root is not None:
            self.progress_var.set(frame_idx)
            self.frame_info.configure(text=f"帧: {frame_idx}/{len(self.frames)-1}")

    def seek_frame(self, value):
        """跳转到指定帧"""
        frame_idx = int(float(value))
        self.display_frame(frame_idx)

    def toggle_play(self):
        """切换播放/暂停状态"""
        self.is_playing = not self.is_playing

        if self.is_playing:
            self.play_button.configure(text="暂停")
            self.play_frames()
        else:
            self.play_button.configure(text="播放")

    def play_frames(self):
        """开始播放帧序列"""
        if not self.is_playing:
            return

        next_frame = self.current_frame_idx + 1
        if next_frame >= len(self.frames):
            next_frame = 0

        self.display_frame(next_frame)

        # 计算下一帧的延迟时间
        if next_frame + 1 < len(self.frames):
            time_diff = self.frames[next_frame + 1]['timestamp'] - self.frames[next_frame]['timestamp']
            delay = int(time_diff * 1000 / self.speed_var.get())
        else:
            delay = 100  # 默认延迟

        # 使用tkinter的after方法安排下一帧
        if self.root is not None:
            self.root.after(max(10, delay), self.play_frames)

    def save_visualization(self, output_dir):
        """保存可视化结果为图像和视频"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        self.status_var.set("正在保存可视化结果...")

        # 在单独的线程中保存可视化，避免GUI冻结
        threading.Thread(target=self._save_visualization_thread,
                         args=(output_dir,), daemon=True).start()

    def _save_visualization_thread(self, output_dir):
        """在后台线程中保存可视化"""
        try:
            # 保存每一帧的图像
            for i, frame in enumerate(self.frames):
                # 显示当前帧
                self.root.after(0, lambda idx=i: self.display_frame(idx))
                time.sleep(0.1)  # 让渲染完成

                # 保存点云图像
                # 这需要从Open3D获取渲染结果，这里使用模拟方法

                # 保存地图图像
                map_image_path = os.path.join(output_dir, f"map_{i:04d}.png")
                self.map_fig.savefig(map_image_path, dpi=100, bbox_inches='tight')

                # 更新状态
                self.root.after(0, lambda i=i: self.status_var.set(f"已保存帧 {i+1}/{len(self.frames)}"))

            # 可选：使用ffmpeg将图像序列转换为视频

            self.root.after(0, lambda: self.status_var.set("可视化结果保存完成"))

        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"保存时出错: {str(e)}"))

def main():
    """主函数"""
    root = tk.Tk()
    app = LidarMapVisualizer(root)
    root.mainloop()

if __name__ == "__main__":
    main()
