"""Onboard ROS 2 service & node supervisor for Go2 Nav Studio.

Manages start/stop/restart and live log tailing for:
- nav_stack : Onboard autonomous navigation (go2_onboard_bridge + live_global_planner + scan_planner_node + closed_loop_controller)
- point_lio : Point-LIO 3D LiDAR-Inertial mapping (with Go2 /utlidar/cloud & /utlidar/imu config)
- camera    : RealSense RGB-D driver (/home/unitree/lio_record/start_cam.sh)
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ros_bridge import build_ros_env_prefix


class OnboardServiceManager:
    """Supervises managed onboard ROS 2 processes with process-group cleanup and log files."""

    def __init__(self, studio_root: Path):
        self.studio_root = Path(studio_root)
        self.logs_dir = self.studio_root / "logs"
        self.data_dir = self.studio_root / "data"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._procs: Dict[str, Dict[str, Any]] = {}
        self._ext_cache: Dict[str, Any] = {}
        self._ensure_point_lio_config()

    def _ensure_point_lio_config(self) -> Path:
        """Create a Go2-ready Point-LIO config using /utlidar/cloud & /utlidar/imu if source yaml exists."""
        dst = self.data_dir / "point_lio_go2.yaml"
        if dst.exists():
            return dst
        src = Path("/home/unitree/go2_loc_ws/src/point_lio/config/unilidar_l1.yaml")
        if src.exists():
            txt = src.read_text(encoding="utf-8")
            txt = txt.replace('"/unilidar/cloud"', '"/utlidar/cloud"')
            txt = txt.replace('"/unilidar/imu"', '"/utlidar/imu"')
            dst.write_text(txt, encoding="utf-8")
        return dst

    def _service_specs(self) -> Dict[str, Dict[str, Any]]:
        env_prefix = build_ros_env_prefix(self.studio_root)
        prefix = f"{env_prefix} && " if env_prefix else ""
        plio_cfg = self._ensure_point_lio_config()
        plio_ws = Path("/home/unitree/go2_loc_ws/install/setup.bash")
        plio_src = f"source '{plio_ws}' && " if plio_ws.exists() else ""

        cam_script = (
            "/home/unitree/lio_record/start_cam.sh"
            if Path("/home/unitree/lio_record/start_cam.sh").exists()
            else "/home/unitree/start_realsense.sh"
        )

        return {
            "nav_stack": {
                "id": "nav_stack",
                "name": "自主避障导航栈",
                "description": "机载直连桥 + 持久全局 A* + SCAN 3D 避障 + 四足护腿控制器（经典步态 / 0.55 m/s）",
                "available": (self.studio_root / "ros2_ws/install/setup.bash").exists()
                or (self.studio_root.parent / "install/setup.bash").exists(),
                "cmd": (
                    f"{prefix}export GO2_STUDIO_ROOT='{self.studio_root}' && "
                    f"exec ros2 launch pct_scan_bridge onboard_go2_nav.launch.py "
                    f"enable_control:=true classic_gait:=true max_vel:=0.55"
                ),
                "match_patterns": ["onboard_go2_nav.launch.py", "scan_planner_node", "live_global_planner"],
            },
            "point_lio": {
                "id": "point_lio",
                "name": "Point-LIO 实时建图",
                "description": "订阅 /utlidar/cloud 与 /utlidar/imu，实时输出高精度 LIO 点云与里程计",
                "available": plio_ws.exists() and plio_cfg.exists(),
                "cmd": (
                    f"{prefix}{plio_src}exec ros2 run point_lio pointlio_mapping "
                    f"--ros-args --params-file '{plio_cfg}' "
                    f"-p use_imu_as_input:=false -p prop_at_freq_of_imu:=true "
                    f"-p point_filter_num:=1 -p space_down_sample:=true "
                    f"-p filter_size_surf:=0.1 -p filter_size_map:=0.1 "
                    f"-p runtime_pos_log_enable:=false"
                ),
                "match_patterns": ["pointlio_mapping"],
            },
            "camera": {
                "id": "camera",
                "name": "RealSense 深度相机",
                "description": "启动 RGB-D 640x480@15fps 彩色与对齐深度流（用于视觉回环与 RTAB 录包）",
                "available": Path(cam_script).exists(),
                "cmd": f"exec bash '{cam_script}'",
                "match_patterns": ["realsense2_camera_node"],
            },
        }

    def _external_pid_check(self, patterns: List[str]) -> Optional[int]:
        for pat in patterns:
            try:
                res = subprocess.run(
                    ["pgrep", "-f", pat],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2.0,
                )
                if res.returncode == 0:
                    for line in res.stdout.splitlines():
                        pid = int(line.strip())
                        if pid != os.getpid():
                            return pid
            except Exception:
                continue
        return None

    def _cached_external_pid(self, service_id: str, patterns: List[str], ttl: float = 1.5) -> Optional[int]:
        now = time.monotonic()
        cached = self._ext_cache.get(service_id)
        if cached is not None and (now - cached[0]) < ttl:
            return cached[1]
        pid = self._external_pid_check(patterns)
        self._ext_cache[service_id] = (now, pid)
        return pid

    def is_running(self, service_id: str) -> bool:
        with self.lock:
            entry = self._procs.get(service_id)
            if entry is not None and entry["proc"].poll() is None:
                return True
            specs = self._service_specs()
            if service_id in specs:
                return self._cached_external_pid(service_id, specs[service_id]["match_patterns"]) is not None
            return False

    def list_services(self) -> List[Dict[str, Any]]:
        with self.lock:
            specs = self._service_specs()
            out: List[Dict[str, Any]] = []
            for sid, spec in specs.items():
                entry = self._procs.get(sid)
                running = False
                pid: Optional[int] = None
                uptime_sec: Optional[float] = None
                managed = False
                if entry is not None and entry["proc"].poll() is None:
                    running = True
                    pid = entry["proc"].pid
                    uptime_sec = round(time.time() - entry["start_time"], 1)
                    managed = True
                else:
                    ext_pid = self._external_pid_check(spec["match_patterns"])
                    if ext_pid is not None:
                        running = True
                        pid = ext_pid
                out.append(
                    {
                        "id": sid,
                        "name": spec["name"],
                        "description": spec["description"],
                        "available": spec["available"],
                        "running": running,
                        "managed": managed,
                        "pid": pid,
                        "uptime_sec": uptime_sec,
                    }
                )
            return out

    def start(self, service_id: str) -> Dict[str, Any]:
        with self.lock:
            specs = self._service_specs()
            if service_id not in specs:
                raise KeyError(f"未知服务: {service_id}")
            spec = specs[service_id]
            if not spec["available"]:
                raise RuntimeError(f"服务 {spec['name']} 依赖未就绪")
            if self.is_running(service_id):
                return {"status": "already_running", "service": service_id}

            log_path = self.logs_dir / f"{service_id}.log"
            log_fp = open(log_path, "wb")
            proc = subprocess.Popen(
                spec["cmd"],
                shell=True,
                executable="/bin/bash",
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._procs[service_id] = {
                "proc": proc,
                "log_fp": log_fp,
                "start_time": time.time(),
            }
            self._ext_cache.pop(service_id, None)
            return {"status": "started", "service": service_id, "pid": proc.pid}

    def stop(self, service_id: str) -> Dict[str, Any]:
        with self.lock:
            specs = self._service_specs()
            if service_id not in specs:
                raise KeyError(f"未知服务: {service_id}")

            entry = self._procs.pop(service_id, None)
            if entry is not None:
                proc = entry["proc"]
                if proc.poll() is None:
                    for sig, wait_s in ((signal.SIGINT, 3.0), (signal.SIGTERM, 2.0), (signal.SIGKILL, 1.0)):
                        try:
                            os.killpg(os.getpgid(proc.pid), sig)
                            proc.wait(timeout=wait_s)
                            break
                        except Exception:
                            continue
                try:
                    entry["log_fp"].close()
                except Exception:
                    pass

            # Clean up any orphan/external processes matching this service
            for pat in specs[service_id]["match_patterns"]:
                try:
                    subprocess.run(["pkill", "-INT", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    pass
            time.sleep(0.3)
            for pat in specs[service_id]["match_patterns"]:
                try:
                    subprocess.run(["pkill", "-TERM", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    pass
            self._ext_cache[service_id] = (time.monotonic(), None)
            return {"status": "stopped", "service": service_id}

    def restart(self, service_id: str) -> Dict[str, Any]:
        self.stop(service_id)
        time.sleep(0.4)
        return self.start(service_id)

    def stop_all(self) -> None:
        for sid in list(self._procs.keys()):
            try:
                self.stop(sid)
            except Exception:
                pass

    def get_logs(self, service_id: str, tail_lines: int = 80) -> str:
        log_path = self.logs_dir / f"{service_id}.log"
        if not log_path.exists():
            return "(暂无日志)"
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max(10, min(tail_lines, 300)) :])
        except Exception as exc:
            return f"读取日志失败: {exc}"
