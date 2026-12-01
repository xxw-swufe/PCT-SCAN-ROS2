"""Flexible on-robot ROS 2 bag topic recorder, preset manager, and bag library.

Features:
- Real-time `ros2 topic list -t` discovery categorized by subsystem
- Built-in Point-LIO / RTAB-Map / Nav-Diag / Minimal presets + user custom saved presets
- Automatic Foxy `best_effort` QoS override YAML generation (without `--max-cache-size`)
- Live recording metrics (elapsed sec, live MB size, active topics)
- Lightweight scenario tagging (name, terrain tag, notes) stored beside each bag
- On-demand `ros2 bag info`, delete, and `.tar.gz` download archive generation
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ros_bridge import build_ros_env_prefix


BUILTIN_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "point_lio",
        "name": "Point-LIO 建图（推荐）",
        "builtin": True,
        "description": "激光点云 + IMU + 里程计 + 机器狗姿态/遥控，最适合 Point-LIO 建图",
        "topics": [
            "/utlidar/cloud",
            "/utlidar/imu",
            "/utlidar/robot_odom",
            "/utlidar/robot_pose",
            "/utlidar/lidar_state",
            "/sportmodestate",
            "/lowstate",
            "/wirelesscontroller",
        ],
    },
    {
        "id": "point_lio_cam",
        "name": "Point-LIO + 深度相机 (RTAB)",
        "builtin": True,
        "description": "在 Point-LIO 核心基础上叠加 RealSense 彩色/对齐深度图（自动检测并启动相机）",
        "topics": [
            "/utlidar/cloud",
            "/utlidar/imu",
            "/utlidar/robot_odom",
            "/utlidar/robot_pose",
            "/utlidar/lidar_state",
            "/sportmodestate",
            "/lowstate",
            "/wirelesscontroller",
            "/camera/color/image_raw",
            "/camera/aligned_depth_to_color/image_raw",
            "/camera/color/camera_info",
            "/camera/aligned_depth_to_color/camera_info",
        ],
    },
    {
        "id": "lidar_imu_min",
        "name": "极简雷达 + IMU",
        "builtin": True,
        "description": "体积极小，仅录核心雷达、IMU 和里程计",
        "topics": [
            "/utlidar/cloud",
            "/utlidar/imu",
            "/utlidar/robot_odom",
        ],
    },
    {
        "id": "nav_diag",
        "name": "导航避障全链路诊断",
        "builtin": True,
        "description": "排查避障/规划/控制问题用：校准点云、代价图、全局与局部路径、速度与日志",
        "topics": [
            "/go2_real/odom",
            "/go2_real/cloud",
            "/go2_real/cloud_world",
            "/go2_real/rc",
            "/move_base_simple/goal",
            "/pct_path",
            "/global_costmap",
            "/planning/bspline",
            "/optimal_list",
            "/cmd_vel",
            "/rosout",
        ],
    },
]

# Known sensor topics that MUST use best_effort on Go2 Foxy to prevent frame drops
QOS_DEPTH_HINTS: Dict[str, int] = {
    "/utlidar/imu": 1000,
    "/utlidar/cloud": 60,
    "/utlidar/cloud_base": 60,
    "/utlidar/cloud_deskewed": 60,
    "/utlidar/robot_odom": 300,
    "/utlidar/robot_pose": 300,
    "/sportmodestate": 500,
    "/lf/sportmodestate": 100,
    "/lowstate": 800,
    "/lf/lowstate": 100,
    "/wirelesscontroller": 200,
    "/camera/color/image_raw": 60,
    "/camera/aligned_depth_to_color/image_raw": 60,
    "/camera/color/camera_info": 60,
    "/camera/aligned_depth_to_color/camera_info": 60,
    "/go2_real/odom": 200,
    "/go2_real/cloud": 60,
    "/go2_real/cloud_world": 60,
    "/go2_real/rc": 100,
}

TERRAIN_TAGS = ["走廊通道", "凳子/家具密集区", "窄门/转角", "开阔场地", "坡道/台阶", "户外复杂地形", "自定义"]


def classify_topic(name: str, msg_type: str = "") -> str:
    low = name.lower()
    if any(k in low for k in ("/utlidar/", "/unilidar/", "imu", "lidar", "/go2_real/cloud")):
        return "lidar_imu"
    if any(k in low for k in ("/camera/", "image", "video")):
        return "camera"
    if any(k in low for k in ("sportmode", "lowstate", "lowcmd", "wireless", "cmd_vel", "/go2_real/rc", "/go2_real/odom")):
        return "motion_rc"
    if any(k in low for k in ("pct_path", "bspline", "costmap", "optimal_list", "goal", "planning", "grid_map")):
        return "navigation"
    if any(k in low for k in ("slam", "lio", "cloud_registered", "odometry", "mapping", "loc/")):
        return "slam"
    return "other"


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


class TopicRecorderManager:
    """Manages topic discovery, presets, custom ROS 2 bag recording, and bag library."""

    def __init__(self, studio_root: Path, bags_root: Path, data_dir: Path):
        self.studio_root = Path(studio_root)
        self.bags_root = Path(bags_root)
        self.data_dir = Path(data_dir)
        self.bags_root.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.presets_file = self.data_dir / "recorder_presets.json"
        self.lock = threading.RLock()

        self._active: Optional[Dict[str, Any]] = None
        self._info_cache: Dict[str, Dict[str, Any]] = {}

    def _run_ros_cmd(self, cmd_body: str, timeout: float = 12.0) -> subprocess.CompletedProcess:
        prefix = build_ros_env_prefix(self.studio_root)
        full = f"{prefix} && {cmd_body}" if prefix else cmd_body
        return subprocess.run(
            full,
            shell=True,
            executable="/bin/bash",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )

    def discover_topics(self) -> Dict[str, Any]:
        """Run `ros2 topic list -t` and return structured, categorized topic entries."""
        topics: List[Dict[str, Any]] = []
        error = ""
        try:
            res = self._run_ros_cmd("ros2 topic list -t", timeout=8.0)
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    m = re.match(r"^(\S+)\s+\[(.+)\]$", line)
                    if m:
                        name, msg_type = m.group(1), m.group(2)
                    else:
                        name, msg_type = line.split()[0], ""
                    topics.append(
                        {
                            "name": name,
                            "type": msg_type,
                            "category": classify_topic(name, msg_type),
                            "best_effort_hint": name in QOS_DEPTH_HINTS
                            or any(k in msg_type for k in ("PointCloud2", "Imu", "Image", "Odometry")),
                            "live": True,
                        }
                    )
            else:
                error = (res.stderr or "ros2 topic list failed").strip()
        except Exception as exc:
            error = str(exc)

        topics.sort(key=lambda item: (item["category"], item["name"]))
        return {
            "topics": topics,
            "count": len(topics),
            "error": error,
            "presets": self.list_presets(),
            "terrain_tags": TERRAIN_TAGS,
        }

    def list_presets(self) -> List[Dict[str, Any]]:
        custom: List[Dict[str, Any]] = []
        if self.presets_file.exists():
            try:
                loaded = json.loads(self.presets_file.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    custom = loaded
            except Exception:
                custom = []
        return list(BUILTIN_PRESETS) + custom

    def save_preset(self, name: str, topics: List[str], description: str = "") -> Dict[str, Any]:
        clean_name = name.strip()
        clean_topics = sorted({t.strip() for t in topics if t and t.strip().startswith("/")})
        if not clean_name:
            raise ValueError("预设名称不能为空")
        if not clean_topics:
            raise ValueError("请至少选择一个话题")

        preset_id = "custom_" + re.sub(r"[^a-zA-Z0-9_]+", "_", clean_name.lower()).strip("_")
        if len(preset_id) < 8:
            preset_id = f"custom_{int(time.time())}"

        custom: List[Dict[str, Any]] = []
        if self.presets_file.exists():
            try:
                custom = json.loads(self.presets_file.read_text(encoding="utf-8"))
            except Exception:
                custom = []
        custom = [p for p in custom if p.get("id") != preset_id and p.get("name") != clean_name]
        entry = {
            "id": preset_id,
            "name": clean_name,
            "builtin": False,
            "description": description.strip() or f"自定义 {len(clean_topics)} 个话题",
            "topics": clean_topics,
        }
        custom.append(entry)
        self.presets_file.write_text(json.dumps(custom, indent=2, ensure_ascii=False), encoding="utf-8")
        return entry

    def delete_preset(self, preset_id: str) -> bool:
        if not self.presets_file.exists():
            return False
        try:
            custom = json.loads(self.presets_file.read_text(encoding="utf-8"))
        except Exception:
            return False
        new_list = [p for p in custom if p.get("id") != preset_id]
        if len(new_list) == len(custom):
            return False
        self.presets_file.write_text(json.dumps(new_list, indent=2, ensure_ascii=False), encoding="utf-8")
        return True

    def _build_qos_override(self, topics: List[str], out_path: Path) -> Optional[Path]:
        overrides: Dict[str, Dict[str, Any]] = {}
        for t in topics:
            if t in QOS_DEPTH_HINTS:
                overrides[t] = {
                    "reliability": "best_effort",
                    "durability": "volatile",
                    "history": "keep_last",
                    "depth": int(QOS_DEPTH_HINTS[t]),
                }
            elif any(k in t.lower() for k in ("/utlidar/", "/camera/", "/go2_real/", "imu", "cloud", "odom")):
                overrides[t] = {
                    "reliability": "best_effort",
                    "durability": "volatile",
                    "history": "keep_last",
                    "depth": 100,
                }
        if not overrides:
            return None
        out_path.write_text(yaml.safe_dump(overrides, sort_keys=False), encoding="utf-8")
        return out_path

    def start_recording(
        self,
        topics: List[str],
        name_prefix: str = "GO2_BAG",
        duration_sec: int = 0,
        auto_qos: bool = True,
        scenario_tag: str = "",
        scenario_notes: str = "",
        service_mgr: Any = None,
        auto_start_camera: bool = True,
    ) -> Dict[str, Any]:
        with self.lock:
            if self._active is not None and self._active["proc"].poll() is None:
                raise RuntimeError("已有录包任务正在运行，请先停止当前录制")

            clean_topics = [t.strip() for t in topics if t and t.strip().startswith("/")]
            clean_topics = list(dict.fromkeys(clean_topics))
            if not clean_topics:
                raise ValueError("请至少选择一个要录制的话题")

            # Disk free safety check (>= 5 GB)
            free_gb = shutil.disk_usage(self.bags_root).free / (1024 ** 3)
            if free_gb < 5.0:
                raise RuntimeError(f"磁盘剩余空间不足（仅剩 {free_gb:.1f} GB），请先清理旧包")

            # Auto-start RealSense camera if camera topics were requested
            needs_cam = any(t.startswith("/camera/") for t in clean_topics)
            cam_note = ""
            if needs_cam and auto_start_camera and service_mgr is not None:
                if not service_mgr.is_running("camera"):
                    try:
                        service_mgr.start("camera")
                        cam_note = "已自动拉起 RealSense 相机"
                        time.sleep(2.0)
                    except Exception as exc:
                        cam_note = f"相机自动启动失败: {exc}"

            safe_prefix = re.sub(r"[^A-Za-z0-9_\-]+", "_", (name_prefix or "GO2_BAG").strip()).strip("_") or "GO2_BAG"
            ts = time.strftime("%Y%m%d_%H%M%S")
            bag_name = f"{safe_prefix}_{ts}"
            bag_dir = self.bags_root / bag_name

            qos_file = self.data_dir / f".qos_{bag_name}.yaml"
            qos_path = self._build_qos_override(clean_topics, qos_file) if auto_qos else None

            env_prefix = build_ros_env_prefix(self.studio_root)
            prefix_part = f"{env_prefix} && " if env_prefix else ""
            qos_arg = f"--qos-profile-overrides-path '{qos_path}' " if qos_path else ""
            quoted_topics = " ".join(f"'{t}'" for t in clean_topics)
            # Never pass --max-cache-size on Foxy (causes SIGINT flush bug)
            if duration_sec and int(duration_sec) > 0:
                rec_cmd = f"exec timeout -s INT {int(duration_sec)} ros2 bag record -o '{bag_dir}' {qos_arg}{quoted_topics}"
            else:
                rec_cmd = f"exec ros2 bag record -o '{bag_dir}' {qos_arg}{quoted_topics}"

            log_path = self.studio_root / "logs" / "recorder.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fp = open(log_path, "wb")
            proc = subprocess.Popen(
                f"{prefix_part}{rec_cmd}",
                shell=True,
                executable="/bin/bash",
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            self._active = {
                "bag_name": bag_name,
                "bag_dir": bag_dir,
                "proc": proc,
                "log_fp": log_fp,
                "qos_file": qos_file,
                "start_time": time.time(),
                "duration_sec": int(duration_sec or 0),
                "topics": clean_topics,
                "auto_qos": bool(auto_qos),
                "scenario_tag": scenario_tag.strip(),
                "scenario_notes": scenario_notes.strip(),
                "cam_note": cam_note,
                "finalized": False,
            }
            return self.get_recording_status()

    def _finalize_if_finished_locked(self) -> None:
        act = self._active
        if act is None:
            return
        if act["proc"].poll() is None:
            return
        if not act["finalized"]:
            act["finalized"] = True
            try:
                act["log_fp"].close()
            except Exception:
                pass
            if act["qos_file"].exists():
                try:
                    act["qos_file"].unlink()
                except Exception:
                    pass
            bag_dir: Path = act["bag_dir"]
            if bag_dir.exists():
                meta = {
                    "bag_name": act["bag_name"],
                    "scenario_tag": act["scenario_tag"],
                    "scenario_notes": act["scenario_notes"],
                    "topics": act["topics"],
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(act["start_time"])),
                    "duration_sec": round(time.time() - act["start_time"], 1),
                    "size_mb": round(_dir_size_bytes(bag_dir) / (1024 * 1024), 2),
                }
                try:
                    (bag_dir / "scenario_meta.json").write_text(
                        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                except Exception:
                    pass
        self._active = None

    def stop_recording(self) -> Dict[str, Any]:
        with self.lock:
            act = self._active
            if act is None:
                return {"recording": False, "message": "当前没有正在进行的录包"}
            proc = act["proc"]
            bag_name = act["bag_name"]
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                    proc.wait(timeout=6.0)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        proc.wait(timeout=2.0)
                    except Exception:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except Exception:
                            pass
            self._finalize_if_finished_locked()
            bag_dir = self.bags_root / bag_name
            ok = (bag_dir / "metadata.yaml").exists()
            return {
                "recording": False,
                "bag_name": bag_name,
                "saved": ok,
                "size_mb": round(_dir_size_bytes(bag_dir) / (1024 * 1024), 2) if bag_dir.exists() else 0.0,
            }

    def get_recording_status(self) -> Dict[str, Any]:
        with self.lock:
            self._finalize_if_finished_locked()
            act = self._active
            if act is None:
                return {"recording": False}
            elapsed = round(time.time() - act["start_time"], 1)
            size_mb = round(_dir_size_bytes(act["bag_dir"]) / (1024 * 1024), 2)
            return {
                "recording": True,
                "bag_name": act["bag_name"],
                "elapsed_sec": elapsed,
                "duration_sec": act["duration_sec"],
                "size_mb": size_mb,
                "topic_count": len(act["topics"]),
                "topics": act["topics"],
                "scenario_tag": act["scenario_tag"],
                "scenario_notes": act["scenario_notes"],
                "cam_note": act["cam_note"],
            }

    def list_bags(self) -> List[Dict[str, Any]]:
        self.get_recording_status()
        items: List[Dict[str, Any]] = []
        if not self.bags_root.exists():
            return items
        for entry in sorted(self.bags_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not entry.is_dir():
                continue
            meta_file = entry / "metadata.yaml"
            sc_file = entry / "scenario_meta.json"
            sc = {}
            if sc_file.exists():
                try:
                    sc = json.loads(sc_file.read_text(encoding="utf-8"))
                except Exception:
                    sc = {}
            size_mb = round(_dir_size_bytes(entry) / (1024 * 1024), 2)
            mtime_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry.stat().st_mtime))
            topic_count = len(sc.get("topics", []))
            duration_s = sc.get("duration_sec")
            if meta_file.exists() and (not topic_count or duration_s is None):
                try:
                    y = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
                    info = y.get("rosbag2_bagfile_information", {})
                    if not topic_count:
                        topic_count = len(info.get("topics_with_message_count", []))
                    if duration_s is None:
                        dur_ns = info.get("duration", {}).get("nanoseconds", 0)
                        duration_s = round(dur_ns / 1e9, 1)
                except Exception:
                    pass
            items.append(
                {
                    "name": entry.name,
                    "valid": meta_file.exists(),
                    "size_mb": size_mb,
                    "mtime": mtime_str,
                    "topic_count": topic_count,
                    "duration_sec": duration_s,
                    "scenario_tag": sc.get("scenario_tag", ""),
                    "scenario_notes": sc.get("scenario_notes", ""),
                }
            )
        return items

    def _safe_bag_dir(self, bag_name: str) -> Path:
        if not re.match(r"^[A-Za-z0-9_.\-]+$", bag_name) or ".." in bag_name:
            raise ValueError("非法的包名")
        target = (self.bags_root / bag_name).resolve()
        if target.parent != self.bags_root.resolve() or not target.is_dir():
            raise FileNotFoundError(f"未找到数据袋: {bag_name}")
        return target

    def get_bag_info(self, bag_name: str) -> Dict[str, Any]:
        target = self._safe_bag_dir(bag_name)
        meta_file = target / "metadata.yaml"
        sc_file = target / "scenario_meta.json"
        sc = json.loads(sc_file.read_text(encoding="utf-8")) if sc_file.exists() else {}
        topics_detail: List[Dict[str, Any]] = []
        duration_sec = 0.0
        total_msgs = 0
        raw_text = ""

        if meta_file.exists():
            try:
                y = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
                info = y.get("rosbag2_bagfile_information", {})
                duration_sec = round(info.get("duration", {}).get("nanoseconds", 0) / 1e9, 2)
                total_msgs = int(info.get("message_count", 0))
                for t in info.get("topics_with_message_count", []):
                    tm = t.get("topic_metadata", {})
                    cnt = int(t.get("message_count", 0))
                    hz = round(cnt / duration_sec, 1) if duration_sec > 0.1 else 0.0
                    topics_detail.append(
                        {
                            "name": tm.get("name", ""),
                            "type": tm.get("type", ""),
                            "count": cnt,
                            "hz": hz,
                        }
                    )
            except Exception as exc:
                raw_text = str(exc)

        if not topics_detail:
            try:
                res = self._run_ros_cmd(f"ros2 bag info '{target}'", timeout=8.0)
                raw_text = res.stdout or res.stderr
            except Exception as exc:
                raw_text = str(exc)

        return {
            "name": bag_name,
            "path": str(target),
            "size_mb": round(_dir_size_bytes(target) / (1024 * 1024), 2),
            "duration_sec": duration_sec,
            "total_messages": total_msgs,
            "topics": sorted(topics_detail, key=lambda x: x["name"]),
            "scenario_tag": sc.get("scenario_tag", ""),
            "scenario_notes": sc.get("scenario_notes", ""),
            "raw_info": raw_text,
        }

    def update_bag_meta(self, bag_name: str, scenario_tag: str, scenario_notes: str) -> Dict[str, Any]:
        target = self._safe_bag_dir(bag_name)
        sc_file = target / "scenario_meta.json"
        sc = json.loads(sc_file.read_text(encoding="utf-8")) if sc_file.exists() else {"bag_name": bag_name}
        sc["scenario_tag"] = scenario_tag.strip()
        sc["scenario_notes"] = scenario_notes.strip()
        sc_file.write_text(json.dumps(sc, indent=2, ensure_ascii=False), encoding="utf-8")
        return sc

    def delete_bag(self, bag_name: str) -> bool:
        target = self._safe_bag_dir(bag_name)
        shutil.rmtree(target)
        return True

    def create_download_archive(self, bag_name: str) -> Path:
        target = self._safe_bag_dir(bag_name)
        tmp_dir = Path(tempfile.gettempdir()) / "go2_studio_downloads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        archive = tmp_dir / f"{bag_name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(target, arcname=bag_name)
        return archive
