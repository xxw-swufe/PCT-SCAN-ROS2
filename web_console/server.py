import os
import sys
import json
import time
import subprocess
import re
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

app = FastAPI(title="Go2 Quadruped Navigation DataStudio", version="1.1.0")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SCENES_DIR = BASE_DIR / "datasets" / "annotated_scenes"
STATIC_DIR = BASE_DIR / "static"
SCENES_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

ROBOT_IP = "10.243.252.50"
ROBOT_USER = "unitree"

# ----------------- Models -----------------
class ObstacleItem(BaseModel):
    name: str = "障碍物1"
    type: str = "box"  # box, cylinder, wall
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    length: float = 0.5
    width: float = 0.5
    height: float = 0.8
    clearance: float = 0.4
    rough_desc: str = "前方约2米"
    description: str = ""

class Waypoint(BaseModel):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

class SceneAnnotation(BaseModel):
    id: str
    name: str
    bag_name: Optional[str] = ""
    scenario_type: str = "staircase"  # staircase, ramp, corridor, obstacle_field, outdoor
    description: str = ""
    start_point: Waypoint = Waypoint(x=0.0, y=0.0, z=0.0)
    goal_point: Waypoint = Waypoint(x=10.0, y=0.0, z=0.0)
    floor_count: int = 1
    height_gain: float = 0.0
    obstacles: List[ObstacleItem] = []
    created_at: str = ""
    updated_at: str = ""

class RecordRequest(BaseModel):
    with_camera: bool = False
    duration: int = 60  # seconds, 0 for unlimited
    custom_name: Optional[str] = ""

# ----------------- Utilities -----------------
def check_robot_ping():
    try:
        res = subprocess.run(["ping", "-c", "2", "-W", "1", ROBOT_IP], stdout=subprocess.DEVNULL)
        return res.returncode == 0
    except Exception:
        return False

def run_ssh_command(cmd: str, timeout: int = 15):
    try:
        ssh_cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3",
            f"{ROBOT_USER}@{ROBOT_IP}", cmd
        ]
        res = subprocess.run(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
        return res.returncode == 0, res.stdout, res.stderr
    except subprocess.TimeoutExpired:
        return False, "", "Timeout expired"
    except Exception as e:
        return False, "", str(e)

# ----------------- APIs -----------------

@app.post("/api/settings/robot_ip")
def set_robot_ip(ip: str):
    global ROBOT_IP
    ROBOT_IP = ip.strip()
    return {"status": "ok", "robot_ip": ROBOT_IP}

@app.get("/api/status")
def get_status():
    is_online = check_robot_ping()
    disk_usage = ""
    cpu_info = ""
    is_recording = False
    if is_online:
        # Check if actually recording
        ok_p, out_p, _ = run_ssh_command("ps -eo pid,args | grep '[r]os2 bag record' || true")
        if ok_p and out_p.strip():
            is_recording = True

        ok, out, _ = run_ssh_command("df -h / | tail -n 1 && free -h | grep Mem")
        if ok and out:
            lines = out.strip().split("\n")
            if len(lines) >= 1:
                parts = lines[0].split()
                if len(parts) >= 4:
                    disk_usage = f"剩余 {parts[3]} (已用 {parts[4]})"
            if len(lines) >= 2:
                m_parts = lines[1].split()
                if len(m_parts) >= 7:
                    cpu_info = f"可用内存 {m_parts[6]}"
    
    return {
        "robot_ip": ROBOT_IP,
        "online": is_online,
        "is_recording": is_recording,
        "robot_model": "Unitree Go2 (Orin 6-core)",
        "remote_disk": disk_usage or "未知",
        "remote_mem": cpu_info or "未知",
        "host_platform": "Ubuntu 22.04 LTS (ROS 2 Humble)",
        "project_root": str(PROJECT_ROOT)
    }

@app.get("/api/remote/bags")
def list_remote_bags():
    if not check_robot_ping():
        return {"bags": []}
    ok, out, err = run_ssh_command("ls -la /home/unitree/bags 2>/dev/null || true")
    bags = []
    if ok and out:
        for line in out.strip().split("\n"):
            parts = line.split()
            if len(parts) >= 9 and parts[8] not in [".", ".."]:
                bag_name = parts[8]
                date_str = f"{parts[5]} {parts[6]} {parts[7]}"
                bags.append({
                    "name": bag_name,
                    "date": date_str,
                    "path": f"/home/unitree/bags/{bag_name}"
                })
    return {"bags": bags}

@app.delete("/api/remote/bags/{bag_name}")
def delete_remote_bag(bag_name: str):
    # Security check: ensure valid filename without directory traversal
    if not re.match(r'^[A-Za-z0-9_\-]+$', bag_name):
        raise HTTPException(status_code=400, detail="非法数据包名称")
    
    del_cmd = f"rm -rf /home/unitree/bags/{bag_name}"
    ok, out, err = run_ssh_command(del_cmd)
    if not ok:
        raise HTTPException(status_code=500, detail=f"删除失败: {err}")
    return {"status": "deleted", "message": f"机载数据包 {bag_name} 已成功清理"}

@app.post("/api/remote/record/start")
def start_remote_record(req: RecordRequest):
    # Precise check: ensure no active ros2 bag record process
    ok, out, _ = run_ssh_command("ps -eo pid,args | grep '[r]os2 bag record' || true")
    if ok and out.strip():
        raise HTTPException(status_code=400, detail="机器狗当前正在录包中，请先点击停止再启动！")
    
    camera_flag = "" if req.with_camera else "--no-camera"
    duration_flag = f"-d {req.duration}" if req.duration > 0 else ""
    # Add -y flag for non-interactive auto-start
    remote_cmd = f"nohup /home/unitree/lio_record/record.sh -y {camera_flag} {duration_flag} > /tmp/record.log 2>&1 &"
    
    ok, out, err = run_ssh_command(remote_cmd)
    if not ok:
        raise HTTPException(status_code=500, detail=f"启动录包失败: {err}")
    return {"status": "started", "message": "已在机器狗机载成功触发录包程序"}

@app.post("/api/remote/record/stop")
def stop_remote_record():
    ok, out, err = run_ssh_command("pkill -INT -f 'record.sh|ros2 bag record' || true")
    return {"status": "stopped", "message": "已发送优雅终止信号存盘"}

@app.get("/api/scenes")
def list_scenes():
    scenes = []
    for file in SCENES_DIR.glob("*.json"):
        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
                scenes.append(data)
        except Exception:
            continue
    scenes.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return {"scenes": scenes}

@app.get("/api/scenes/{scene_id}")
def get_scene(scene_id: str):
    file_path = SCENES_DIR / f"{scene_id}.json"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="场景未找到")
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

@app.post("/api/scenes/save")
def save_scene(scene: SceneAnnotation):
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    scene_dict = scene.dict()
    if not scene_dict.get("created_at"):
        scene_dict["created_at"] = now_str
    scene_dict["updated_at"] = now_str
    
    file_path = SCENES_DIR / f"{scene.id}.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(scene_dict, f, ensure_ascii=False, indent=2)
    return {"status": "saved", "scene": scene_dict}

@app.delete("/api/scenes/{scene_id}")
def delete_scene(scene_id: str):
    file_path = SCENES_DIR / f"{scene_id}.json"
    if file_path.exists():
        file_path.unlink()
        return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="场景不存在")

@app.post("/api/pipeline/run_astar")
def run_astar_test(scene_name: str = "building"):
    script = PROJECT_ROOT / "scripts" / f"test_pct_{scene_name.lower()}_astar.sh"
    if not script.exists():
        script = PROJECT_ROOT / "scripts" / "test_pct_building_astar.sh"
    
    try:
        res = subprocess.run([str(script), "--force"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        return {
            "success": res.returncode == 0,
            "output": res.stdout,
            "scene": scene_name
        }
    except Exception as e:
        return {"success": False, "output": str(e), "scene": scene_name}

@app.post("/api/pipeline/run_joint_verify")
def run_joint_verify():
    runner = PROJECT_ROOT / "tools" / "run_verification.sh"
    try:
        res = subprocess.run([str(runner)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=50)
        return {
            "success": res.returncode == 0,
            "output": res.stdout
        }
    except Exception as e:
        return {"success": False, "output": str(e)}

def resolve_map_assets(map_name: str):
    """Resolve matching PCD and human trajectory files for a given tomogram pickle."""
    dataset_dir = PROJECT_ROOT / "dataset"
    if "212356" in map_name:
        pcd_path = dataset_dir / "cruise_212356_scene.pcd"
        traj_path = dataset_dir / "cruise_212356_trajectory.csv"
    elif "building_6f_1f" in map_name:
        pcd_path = dataset_dir / "building_6f_1f_scene.pcd"
        traj_path = dataset_dir / "building_6f_1f_trajectory.csv"
    else:
        pcd_path = dataset_dir / "real_world_scene.pcd"
        traj_path = dataset_dir / "human_ground_truth_trajectory.csv"
    return dataset_dir / map_name, pcd_path, traj_path

@app.get("/api/navigation/maps")
def list_navigation_maps():
    """List available PCD maps and tomogram pickles for user selection."""
    dataset_dir = PROJECT_ROOT / "dataset"
    pickles = [f.name for f in dataset_dir.glob("*.pickle")]
    pcds = [f.name for f in dataset_dir.glob("*.pcd")]
    return {
        "tomograms": sorted(pickles),
        "pcds": sorted(pcds),
        "current_tomogram": "real_world_tomogram.pickle",
        "current_pcd": "real_world_scene.pcd"
    }

@app.get("/api/navigation/real_world_data")
def get_navigation_real_world_data(
    map_name: str = "real_world_tomogram.pickle",
    layer: int = 0
):
    """Return 2D LiDAR points, selected layer costmap, human trajectory, and optimized path."""
    import pickle
    import numpy as np
    
    tomogram_path, pcd_path, human_traj_path = resolve_map_assets(map_name)
    opt_traj_path = PROJECT_ROOT / "dataset" / "ai_optimized_trajectory.csv"
    report_path = PROJECT_ROOT / "dataset" / "ai_optimization_report.json"

    if not tomogram_path.exists():
        raise HTTPException(status_code=404, detail=f"Tomogram pickle {map_name} not found")

    with open(tomogram_path, "rb") as f:
        tomo = pickle.load(f)

    data = tomo["data"]  # (5, layers, nx, ny)
    total_layers = data.shape[1]
    selected_layer = max(0, min(layer, total_layers - 1))
    
    c_selected = np.asarray(data[0, selected_layer], dtype=np.float32)  # Selected layer cost
    elev_selected = np.asarray(data[3, selected_layer], dtype=np.float32)  # Selected layer ground
    elev_c_selected = np.asarray(data[4, selected_layer], dtype=np.float32)  # Selected layer ceiling

    res = float(tomo["resolution"])
    center = [float(tomo["center"][0]), float(tomo["center"][1])]
    slice_h0 = float(tomo["slice_h0"])
    slice_dh = float(tomo["slice_dh"])
    nx, ny = c_selected.shape

    # Downsampled 2D LiDAR points for visualization
    lidar_pts = []
    if pcd_path.exists():
        try:
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(pcd_path))
            pts = np.asarray(pcd.points)
            step = max(1, len(pts) // 3000)
            sampled = pts[::step]
            lidar_pts = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in sampled]
        except Exception:
            pass

    # Human trajectory (ensure start & goal endpoints are included)
    human_pts = []
    if human_traj_path.exists():
        h_data = np.loadtxt(human_traj_path, delimiter=",", skiprows=1)
        step = max(1, len(h_data) // 180)
        sampled_h = h_data[::step, :3]
        if len(h_data) > 0:
            sampled_h = np.vstack([sampled_h, h_data[-1:, :3]])
        human_pts = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in sampled_h]

    # AI Optimized trajectory
    opt_pts = []
    if opt_traj_path.exists():
        o_data = np.loadtxt(opt_traj_path, delimiter=",", skiprows=1)
        if o_data.ndim == 1:
            o_data = o_data.reshape(1, -1)
        opt_pts = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in o_data]

    # Report
    report = {}
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

    # Convert costmap to 2D list: -1.0 denotes unobserved void (NaN ground), >=0 is real cost
    c_masked = np.where(np.isnan(elev_selected), -1.0, np.nan_to_num(c_selected, nan=50.0))
    c_clean = c_masked.tolist()
    
    # Layer stats aligned with C++ A* threshold (cost <= 20.0 is traversable)
    layer_info = []
    for l_i in range(total_layers):
        l_g = data[3, l_i]
        l_c = data[0, l_i]
        valid_cnt = int(np.sum(~np.isnan(l_g)))
        free_cnt = int(np.sum((l_c <= 20.0) & ~np.isnan(l_g)))
        barrier_cnt = int(np.sum((l_c >= 50.0) & ~np.isnan(l_g)))
        g_min = float(np.nanmin(l_g)) if valid_cnt > 0 else 0.0
        g_max = float(np.nanmax(l_g)) if valid_cnt > 0 else 0.0
        layer_info.append({
            "layer_index": l_i,
            "valid_cells": valid_cnt,
            "free_cells": free_cnt,
            "barrier_cells": barrier_cnt,
            "ground_range": [round(g_min, 2), round(g_max, 2)]
        })

    return {
        "map_name": map_name,
        "resolution": res,
        "center": center,
        "slice_h0": slice_h0,
        "slice_dh": slice_dh,
        "total_layers": total_layers,
        "active_layer": selected_layer,
        "layer_info": layer_info,
        "grid_shape": [nx, ny],
        "costmap_layer0": c_clean,
        "lidar_points": lidar_pts,
        "human_trajectory": human_pts,
        "optimized_trajectory": opt_pts,
        "report": report
    }

class InteractivePlanRequest(BaseModel):
    map_name: str = "real_world_tomogram.pickle"
    layer: int = 0
    clearance: float = 0.42
    cost_weight: float = 18.5
    step_weight: float = 1.05

@app.post("/api/navigation/plan_custom")
def run_custom_plan(req: InteractivePlanRequest):
    """Execute on-demand A* path planning with custom user parameters and map."""
    tomogram_path, _, human_traj_path = resolve_map_assets(req.map_name)
    runner_code = f"""
import sys, json, time, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

PROJECT_ROOT = Path("{PROJECT_ROOT}")
tomogram_path = Path("{tomogram_path}")
human_traj_path = Path("{human_traj_path}")

from pct_planner.config import Config
from pct_scan_bridge.dynamic_planner import DynamicLayerTomogramPlanner

planner = DynamicLayerTomogramPlanner(Config(), str(tomogram_path.parent))
planner.centerline_bias_enabled = True
planner.preferred_clearance = {req.clearance}
planner.clearance_cost = {req.cost_weight}
planner.astar_step_cost_weight = {req.step_weight}
planner.loadTomogram(tomogram_path=str(tomogram_path))

human_data = np.loadtxt(human_traj_path, delimiter=",", skiprows=1)
foot_start = np.array([human_data[0, 0], human_data[0, 1], 0.0], dtype=np.float32)
foot_goal = np.array([human_data[-1, 0], human_data[-1, 1], 0.0], dtype=np.float32)

res_s = planner.snap_to_traversable(foot_start, radius_cells=15)
res_g = planner.snap_to_traversable(foot_goal, radius_cells=15)

if not res_s or not res_g:
    print(json.dumps({{"success": False, "error": "起点或终点吸附可通行区域失败"}}))
    sys.exit(0)

s_pose, s_layer = res_s[0], int(res_s[1][0])
g_pose, g_layer = res_g[0], int(res_g[1][0])

t0 = time.perf_counter()
raw_path = planner.plan(s_pose, g_pose, start_layer=s_layer, end_layer=g_layer, optimize=False)
plan_ms = (time.perf_counter() - t0) * 1000.0

if raw_path is None or len(raw_path) == 0:
    print(json.dumps({{"success": False, "error": "A* 规划无可行路径"}}))
    sys.exit(0)

smooth_xyz = gaussian_filter1d(raw_path, sigma=1.3, axis=0)
diffs = np.diff(smooth_xyz, axis=0)
path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))

out_opt = PROJECT_ROOT / "dataset" / "ai_optimized_trajectory.csv"
np.savetxt(out_opt, smooth_xyz, delimiter=",", header="x,y,z", comments="")

print(json.dumps({{
    "success": True,
    "plan_time_ms": plan_ms,
    "length_m": path_len,
    "poses_count": len(raw_path),
    "waypoints": smooth_xyz.tolist()
}}))
"""
    cmd = [
        "bash", "-c",
        f"source {PROJECT_ROOT}/scripts/_pct_scan_env.sh && python3 -c '{runner_code}'"
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
        lines = [line.strip() for line in res.stdout.strip().split("\n") if line.strip().startswith("{") and line.strip().endswith("}")]
        if lines:
            result = json.loads(lines[-1])
            if not result.get("success"):
                raise HTTPException(status_code=400, detail=result.get("error", "规划失败"))
            return result
        else:
            raise HTTPException(status_code=500, detail=f"执行失败: {res.stderr or res.stdout}")
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/navigation/comparison_plot")
def get_comparison_plot():
    plot_file = PROJECT_ROOT / "dataset" / "trajectory_comparison.png"
    if not plot_file.exists():
        raise HTTPException(status_code=404, detail="Comparison plot not generated yet")
    return FileResponse(str(plot_file), media_type="image/png")

@app.post("/api/navigation/run_tuning")
def run_navigation_tuning():
    runner = PROJECT_ROOT / "tools" / "run_ai_tuner.sh"
    try:
        res = subprocess.run(["bash", str(runner)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        # Also regenerate comparison plot
        plotter = PROJECT_ROOT / "tools" / "generate_comparison_plot.py"
        if plotter.exists():
            subprocess.run(["python3", str(plotter)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
        return {
            "success": res.returncode == 0,
            "output": res.stdout
        }
    except Exception as e:
        return {"success": False, "output": str(e)}

# ==========================================
# 真实数据包回放引擎 (Bag Replay Engine)
# ==========================================
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
try:
    from bag_replay_indexer import generate_replay_timeline, CACHE_DIR
except ImportError:
    generate_replay_timeline = None

sys.path.insert(0, str(BASE_DIR))
from mission_manager import (
    LEARNED_PARAMS_JSON,
    LiveMissionManager,
    apply_learned_params,
    evaluate_and_tune_missions,
    export_training_npz,
)

mission_mgr = LiveMissionManager(PROJECT_ROOT)


class LiveGoalRequest(BaseModel):
    x: float
    y: float
    yaw: float = 0.0
    record: Optional[bool] = None


class RecordToggleRequest(BaseModel):
    enabled: bool


@app.get("/api/live/state")
def get_live_state(since_map_seq: int = -1):
    return mission_mgr.get_live_state(since_map_seq=since_map_seq)


@app.post("/api/live/goal")
def post_live_goal(req: LiveGoalRequest):
    try:
        return mission_mgr.send_goal(req.x, req.y, req.yaw, req.record)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/live/cancel")
def post_live_cancel():
    return mission_mgr.cancel_navigation()


@app.post("/api/live/clear_map")
def post_live_clear_map():
    return mission_mgr.clear_map()


@app.post("/api/live/record_toggle")
def post_record_toggle(req: RecordToggleRequest):
    return mission_mgr.set_auto_record(req.enabled)


@app.get("/api/missions/list")
def list_missions():
    learned = None
    if LEARNED_PARAMS_JSON.exists():
        try:
            learned = json.loads(LEARNED_PARAMS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"missions": mission_mgr.list_episodes(), "learned": learned}


@app.get("/api/missions/replay/{ep_id}")
def get_mission_replay(ep_id: str):
    if not re.match(r"^[A-Za-z0-9_\-]+$", ep_id):
        raise HTTPException(status_code=400, detail="Invalid episode id")
    try:
        return mission_mgr.get_episode_replay(ep_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/missions/{ep_id}")
def delete_mission(ep_id: str):
    if not re.match(r"^[A-Za-z0-9_\-]+$", ep_id):
        raise HTTPException(status_code=400, detail="Invalid episode id")
    if mission_mgr.delete_episode(ep_id):
        return {"status": "deleted", "id": ep_id}
    raise HTTPException(status_code=404, detail="Episode not found")


@app.post("/api/missions/train")
def train_on_missions():
    return evaluate_and_tune_missions(mission_mgr.bags_dir)


@app.post("/api/missions/apply_learned")
def apply_missions_learned():
    return apply_learned_params(PROJECT_ROOT)


@app.post("/api/missions/export_npz")
def export_missions_npz():
    return export_training_npz(mission_mgr.bags_dir)

active_ros2_play_process = None

@app.get("/api/replay/list")
def list_replay_bags():
    bags_dir = PROJECT_ROOT / "dataset" / "real_world_bags"
    if not bags_dir.exists():
        return {"bags": []}
    
    bags = []
    for d in sorted(bags_dir.iterdir()):
        if d.is_dir() and (d / "metadata.yaml").exists():
            # Check cached duration
            cached = CACHE_DIR / f"{d.name}.json"
            duration = None
            total_frames = None
            if cached.exists():
                try:
                    with open(cached, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        duration = meta.get("duration_sec")
                        total_frames = meta.get("total_frames")
                except Exception:
                    pass
            bags.append({
                "name": d.name,
                "cached": cached.exists(),
                "duration_sec": duration,
                "total_frames": total_frames,
                "path": str(d)
            })
    return {"bags": bags, "current_playing": active_ros2_play_process is not None and active_ros2_play_process.poll() is None}

@app.get("/api/replay/timeline")
def get_replay_timeline(bag_name: str = "LIO_RTAB_20261110_212811", force: bool = False):
    if not re.match(r'^[A-Za-z0-9_\-]+$', bag_name):
        raise HTTPException(status_code=400, detail="Invalid bag name")
    try:
        data = generate_replay_timeline(bag_name, force_recompute=force)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate timeline: {str(e)}")

@app.post("/api/replay/ros2_play")
def start_ros2_bag_play(bag_name: str = "LIO_RTAB_20261110_212811", rate: float = 1.0):
    global active_ros2_play_process
    if not re.match(r'^[A-Za-z0-9_\-]+$', bag_name):
        raise HTTPException(status_code=400, detail="Invalid bag name")
    
    bag_path = PROJECT_ROOT / "dataset" / "real_world_bags" / bag_name
    if not bag_path.exists():
        raise HTTPException(status_code=404, detail="Bag not found")
        
    if active_ros2_play_process is not None and active_ros2_play_process.poll() is None:
        active_ros2_play_process.terminate()
        try:
            active_ros2_play_process.wait(timeout=2)
        except Exception:
            active_ros2_play_process.kill()
            
    cmd = f"source {PROJECT_ROOT}/scripts/_pct_scan_env.sh && ros2 bag play '{bag_path}' --rate {rate}"
    active_ros2_play_process = subprocess.Popen(
        cmd, shell=True, executable="/bin/bash",
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    return {"status": "started", "bag_name": bag_name, "rate": rate, "pid": active_ros2_play_process.pid}

@app.post("/api/replay/ros2_stop")
def stop_ros2_bag_play():
    global active_ros2_play_process
    if active_ros2_play_process is not None and active_ros2_play_process.poll() is None:
        active_ros2_play_process.terminate()
        try:
            active_ros2_play_process.wait(timeout=2)
        except Exception:
            active_ros2_play_process.kill()
        active_ros2_play_process = None
        return {"status": "stopped"}
    # Also kill any leftover ros2 bag play processes
    subprocess.run(["pkill", "-f", "ros2 bag play"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"status": "idle"}

@app.get("/api/replay/ros2_status")
def get_ros2_play_status():
    global active_ros2_play_process
    is_running = active_ros2_play_process is not None and active_ros2_play_process.poll() is None
    return {"running": is_running}

# Serve static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def read_root():
    return FileResponse(str(STATIC_DIR / "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8088)
