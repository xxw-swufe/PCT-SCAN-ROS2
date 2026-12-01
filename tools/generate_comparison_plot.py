#!/usr/bin/env python3
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import open3d as o3d

PROJECT_ROOT = Path("/home/xx/PCT-SCAN-ROS2")

def main():
    print("[PLOT] Loading dataset for trajectory comparison...")
    
    # 1. 加载真实点云地图
    pcd_path = PROJECT_ROOT / "dataset" / "real_world_scene.pcd"
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    cloud_pts = np.asarray(pcd.points)
    
    # 分离贴地/机器狗高度实心障碍物 (0.12m ~ 0.45m) 与上方桌面/悬空结构 (0.45m ~ 1.40m)
    low_obs_mask = (cloud_pts[:, 2] >= 0.12) & (cloud_pts[:, 2] < 0.45)
    high_obs_mask = (cloud_pts[:, 2] >= 0.45) & (cloud_pts[:, 2] < 1.40)
    low_obs_pts = cloud_pts[low_obs_mask]
    high_obs_pts = cloud_pts[high_obs_mask]
    
    # 2. 加载人类真实遥控轨迹
    human_traj_path = PROJECT_ROOT / "dataset" / "human_ground_truth_trajectory.csv"
    human_data = np.loadtxt(human_traj_path, delimiter=',', skiprows=1)
    human_pts = human_data[:, :3]
    
    # 3. 加载 AI 优化后最优轨迹
    ai_traj_path = PROJECT_ROOT / "dataset" / "ai_optimized_trajectory.csv"
    ai_pts = np.loadtxt(ai_traj_path, delimiter=',', skiprows=1)
    
    # 4. 加载评估报告数据
    report_path = PROJECT_ROOT / "dataset" / "ai_optimization_report.json"
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
        
    human_len = report["human_baseline"]["length_m"]
    human_jerk = report["human_baseline"]["jerk"]
    ai_len = report["champion_config"]["length_m"]
    ai_jerk = human_jerk * (1.0 - report["champion_config"]["jerk_reduction_pct"] / 100.0)
    
    # ---------------- 绘图 ----------------
    fig = plt.figure(figsize=(14, 6), dpi=150)
    
    # 左子图: 2D 俯视轨迹与真实障碍物分布对比
    ax1 = fig.add_subplot(1, 2, 1)
    
    # 绘制真实环境激光点云 (实心障碍物与桌面高处结构)
    ax1.scatter(high_obs_pts[:, 0], high_obs_pts[:, 1], s=0.6, c='#cbd5e1', alpha=0.28, label='Overhead / Tabletop (0.45~1.4m)')
    ax1.scatter(low_obs_pts[:, 0], low_obs_pts[:, 1], s=1.0, c='#475569', alpha=0.55, label='Walls / Legs / Low Obstacles (0.12~0.45m)')
    
    # 绘制人类真实遥控行走轨迹
    ax1.plot(human_pts[:, 0], human_pts[:, 1], color='#3b82f6', linewidth=2.5, linestyle='-', label=f'Human Demonstration ({human_len:.2f}m)')
    
    # 绘制 AI 优化规划的轨迹
    ax1.plot(ai_pts[:, 0], ai_pts[:, 1], color='#10b981', linewidth=3.0, linestyle='-', label=f'AI Optimized (Champion: {ai_len:.2f}m)')
    
    # 标记起点与终点
    start_pt = human_pts[0]
    goal_pt = human_pts[-1]
    ax1.scatter([start_pt[0]], [start_pt[1]], s=120, c='#22c55e', marker='o', edgecolors='black', zorder=5, label='Start Point')
    ax1.scatter([goal_pt[0]], [goal_pt[1]], s=140, c='#ef4444', marker='*', edgecolors='black', zorder=5, label='Goal Point')
    
    ax1.set_title('Real-World Trajectory Comparison (Top-Down View)', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel('X (meters)', fontsize=10)
    ax1.set_ylabel('Y (meters)', fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='lower left', fontsize=9, framealpha=0.9)
    ax1.set_aspect('equal')
    
    # 聚焦在走廊区域
    margin = 1.0
    x_min = min(human_pts[:, 0].min(), ai_pts[:, 0].min()) - margin
    x_max = max(human_pts[:, 0].max(), ai_pts[:, 0].max()) + margin
    y_min = min(human_pts[:, 1].min(), ai_pts[:, 1].min()) - margin
    y_max = max(human_pts[:, 1].max(), ai_pts[:, 1].max()) + margin
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(y_min, y_max)
    
    # 右子图: 核心量化指标对比柱状图 (平滑度 Jerk 与 路径长度)
    ax2 = fig.add_subplot(1, 2, 2)
    
    labels = ['Path Length (m)\n[Lower = Shorter]', 'Jerk Jerk-Index (m/s³)\n[Lower = Smoother]']
    x = np.arange(len(labels))
    width = 0.35
    
    # 标准化显示
    human_vals = [human_len, human_jerk * 100]  # jerk scaled for visual comparison
    ai_vals = [ai_len, ai_jerk * 100]
    
    rects1 = ax2.bar(x - width/2, human_vals, width, label='Human Demonstration', color='#3b82f6', alpha=0.85)
    rects2 = ax2.bar(x + width/2, ai_vals, width, label='AI Optimized (Champion)', color='#10b981', alpha=0.85)
    
    ax2.set_ylabel('Metric Value', fontsize=10)
    ax2.set_title('Quantitative Benchmark (Human vs AI Optimized)', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, axis='y', linestyle='--', alpha=0.5)
    
    # 标上具体数值
    for rect in rects1:
        h = rect.get_height()
        ax2.annotate(f'{h:.2f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
                     
    for rect in rects2:
        h = rect.get_height()
        ax2.annotate(f'{h:.2f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    output_png = PROJECT_ROOT / "dataset" / "trajectory_comparison.png"
    plt.savefig(str(output_png), bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Comparison figure successfully saved to: {output_png}")

if __name__ == '__main__':
    main()
