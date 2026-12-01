#!/usr/bin/env python3
"""Go2 Nav Studio — 100% Onboard Mobile-First System Tool (Flask 3.0, zero external CDN).

Runs directly on Unitree Go2 Orin (Ubuntu 20.04 / ROS 2 Foxy / Python 3.8) or dev PC,
listens on 0.0.0.0:8088 so any phone/tablet/laptop on the same LAN/hotspot can control:
- Live touch-friendly map & autonomous navigation (goal, cancel, clear map, gait toggle)
- Free-choice ROS 2 topic bag recorder with presets, auto Foxy QoS, and scenario notes
- Onboard service/node manager (Nav Stack, Point-LIO, RealSense Camera) + live logs
- Bag library (bag info, edit notes, tar.gz download, delete)
- Mission replay & offline hyperparameter tuning
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import socket
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, request, send_file, send_from_directory

STUDIO_ROOT = Path(os.environ.get("GO2_STUDIO_ROOT", Path(__file__).resolve().parent)).resolve()
STATIC_DIR = STUDIO_ROOT / "static"
DATA_DIR = STUDIO_ROOT / "data"
MISSIONS_DIR = DATA_DIR / "missions"
DEFAULT_BAGS_ROOT = Path("/home/unitree/bags") if Path("/home/unitree").exists() else (STUDIO_ROOT / "data" / "bags")
BAGS_ROOT = Path(os.environ.get("GO2_BAGS_ROOT", str(DEFAULT_BAGS_ROOT))).resolve()

from mission_trainer import apply_learned_params, evaluate_and_tune_missions  # noqa: E402
from ros_bridge import OnboardRosBridge  # noqa: E402
from service_manager import OnboardServiceManager  # noqa: E402
from topic_recorder import TopicRecorderManager  # noqa: E402

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["JSON_AS_ASCII"] = False
if hasattr(app, "json"):
    app.json.ensure_ascii = False

ros_bridge = OnboardRosBridge(STUDIO_ROOT, MISSIONS_DIR)
service_mgr = OnboardServiceManager(STUDIO_ROOT)
recorder_mgr = TopicRecorderManager(STUDIO_ROOT, BAGS_ROOT, DATA_DIR)


def _cleanup():
    try:
        recorder_mgr.stop_recording()
    except Exception:
        pass


atexit.register(_cleanup)


def _get_local_ips() -> Dict[str, Any]:
    primary = ""
    all_ips = []
    try:
        import subprocess

        res = subprocess.run(
            ["hostname", "-I"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.5,
        )
        if res.returncode == 0:
            for tok in res.stdout.strip().split():
                if "." in tok and not tok.startswith("127.") and not tok.startswith("172.17."):
                    all_ips.append(tok)
    except Exception:
        pass

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip_guess = s.getsockname()[0]
        s.close()
        if ip_guess and not ip_guess.startswith("127."):
            primary = ip_guess
            if primary not in all_ips:
                all_ips.insert(0, primary)
    except Exception:
        pass

    if not primary:
        # Prefer WiFi / LAN address over internal Unitree 192.168.123.x when multiple NICs exist
        non_internal = [ip for ip in all_ips if not ip.startswith("192.168.123.")]
        if non_internal:
            primary = non_internal[0]
        elif all_ips:
            primary = all_ips[0]
        else:
            primary = "127.0.0.1"
    return {"primary_ip": primary, "all_ips": all_ips, "hostname": socket.gethostname()}


def _get_host_resources() -> Dict[str, Any]:
    du = shutil.disk_usage(BAGS_ROOT if BAGS_ROOT.exists() else STUDIO_ROOT)
    disk_free_gb = round(du.free / (1024 ** 3), 1)
    disk_used_pct = round(100.0 * du.used / max(1, du.total), 1)
    mem_avail_gb = None
    mem_total_gb = None
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        vals = {}
        for line in meminfo.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(":")] = int(parts[1])
        if "MemAvailable" in vals and "MemTotal" in vals:
            mem_avail_gb = round(vals["MemAvailable"] / (1024 * 1024), 2)
            mem_total_gb = round(vals["MemTotal"] / (1024 * 1024), 2)
    except Exception:
        pass
    load_1m = round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else 0.0
    return {
        "disk_free_gb": disk_free_gb,
        "disk_used_pct": disk_used_pct,
        "mem_avail_gb": mem_avail_gb,
        "mem_total_gb": mem_total_gb,
        "cpu_load_1m": load_1m,
        "bags_root": str(BAGS_ROOT),
    }


@app.after_request
def _no_cache_api(resp):
    if request.path.startswith("/api/") or request.path == "/":
        resp.headers["Cache-Control"] = "no-store"
    elif request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/")
def index():
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/api/status")
def api_status():
    net = _get_local_ips()
    return jsonify(
        {
            "online": True,
            "robot_ip": net["primary_ip"],
            "hostname": net["hostname"],
            "ros_ready": ros_bridge.ros_ready,
            "ros_error": ros_bridge.ros_error,
            "resources": _get_host_resources(),
            "hardware": ros_bridge.get_hardware_telemetry(),
            "recording": recorder_mgr.get_recording_status(),
            "services": service_mgr.list_services(),
        }
    )


# ----------------- Live Navigation -----------------
@app.route("/api/live/state")
def api_live_state():
    since_seq = request.args.get("since_map_seq", default=-1, type=int)
    nav_running = service_mgr.is_running("nav_stack")
    ros_bridge.sync_nav_running(nav_running)
    state = ros_bridge.get_live_state(since_map_seq=since_seq)
    state["nav_running"] = nav_running
    return jsonify(state)


@app.route("/api/live/goal", methods=["POST"])
def api_live_goal():
    if not service_mgr.is_running("nav_stack"):
        return jsonify({"error": "机载导航栈未启动，请先点击右侧「启动机载导航栈」"}), 409
    body = request.get_json(force=True, silent=True) or {}
    try:
        raw_yaw = body.get("yaw", None)
        yaw = None if raw_yaw is None else float(raw_yaw)
        res = ros_bridge.send_goal(
            float(body["x"]),
            float(body["y"]),
            yaw,
            body.get("record"),
        )
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/live/cancel", methods=["POST"])
def api_live_cancel():
    return jsonify(ros_bridge.cancel_navigation())


@app.route("/api/live/clear_map", methods=["POST"])
def api_live_clear_map():
    return jsonify(ros_bridge.clear_map())


@app.route("/api/live/record_toggle", methods=["POST"])
def api_live_record_toggle():
    body = request.get_json(force=True, silent=True) or {}
    return jsonify(ros_bridge.set_auto_record(bool(body.get("enabled", True))))


@app.route("/api/live/gait", methods=["POST"])
def api_live_gait():
    body = request.get_json(force=True, silent=True) or {}
    return jsonify(ros_bridge.set_gait(str(body.get("gait", "classic"))))


# ----------------- Free Topic Recorder -----------------
@app.route("/api/recorder/topics")
def api_recorder_topics():
    return jsonify(recorder_mgr.discover_topics())


@app.route("/api/recorder/status")
def api_recorder_status():
    return jsonify(recorder_mgr.get_recording_status())


@app.route("/api/recorder/start", methods=["POST"])
def api_recorder_start():
    body = request.get_json(force=True, silent=True) or {}
    try:
        res = recorder_mgr.start_recording(
            topics=body.get("topics") or [],
            name_prefix=body.get("name_prefix", "GO2_BAG"),
            duration_sec=int(body.get("duration_sec", 0) or 0),
            auto_qos=bool(body.get("auto_qos", True)),
            scenario_tag=str(body.get("scenario_tag", "")),
            scenario_notes=str(body.get("scenario_notes", "")),
            service_mgr=service_mgr,
            auto_start_camera=bool(body.get("auto_start_camera", True)),
        )
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/recorder/stop", methods=["POST"])
def api_recorder_stop():
    return jsonify(recorder_mgr.stop_recording())


@app.route("/api/recorder/presets", methods=["GET", "POST"])
def api_recorder_presets():
    if request.method == "GET":
        return jsonify({"presets": recorder_mgr.list_presets()})
    body = request.get_json(force=True, silent=True) or {}
    try:
        entry = recorder_mgr.save_preset(
            name=str(body.get("name", "")),
            topics=body.get("topics") or [],
            description=str(body.get("description", "")),
        )
        return jsonify({"status": "saved", "preset": entry, "presets": recorder_mgr.list_presets()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/recorder/presets/<preset_id>", methods=["DELETE"])
def api_recorder_preset_delete(preset_id: str):
    if recorder_mgr.delete_preset(preset_id):
        return jsonify({"status": "deleted", "presets": recorder_mgr.list_presets()})
    return jsonify({"error": "Preset not found or builtin"}), 404


# ----------------- Bag Library -----------------
@app.route("/api/bags")
def api_bags_list():
    return jsonify({"bags": recorder_mgr.list_bags(), "bags_root": str(BAGS_ROOT)})


@app.route("/api/bags/<bag_name>/info")
def api_bag_info(bag_name: str):
    try:
        return jsonify(recorder_mgr.get_bag_info(bag_name))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/bags/<bag_name>/meta", methods=["POST"])
def api_bag_meta(bag_name: str):
    body = request.get_json(force=True, silent=True) or {}
    try:
        sc = recorder_mgr.update_bag_meta(
            bag_name,
            str(body.get("scenario_tag", "")),
            str(body.get("scenario_notes", "")),
        )
        return jsonify({"status": "updated", "meta": sc})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/bags/<bag_name>/download")
def api_bag_download(bag_name: str):
    try:
        archive = recorder_mgr.create_download_archive(bag_name)
        return send_file(str(archive), as_attachment=True, download_name=f"{bag_name}.tar.gz")
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/bags/<bag_name>", methods=["DELETE"])
def api_bag_delete(bag_name: str):
    try:
        recorder_mgr.delete_bag(bag_name)
        return jsonify({"status": "deleted", "name": bag_name})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


# ----------------- Onboard Services -----------------
@app.route("/api/services")
def api_services_list():
    return jsonify({"services": service_mgr.list_services()})


@app.route("/api/services/<service_id>/<action>", methods=["POST"])
def api_service_action(service_id: str, action: str):
    try:
        if action == "start":
            res = service_mgr.start(service_id)
            if service_id == "nav_stack":
                ros_bridge.sync_nav_running(True)
        elif action == "stop":
            if service_id == "nav_stack":
                ros_bridge.on_nav_stack_stopped()
            res = service_mgr.stop(service_id)
            if service_id == "nav_stack":
                ros_bridge.sync_nav_running(False)
        elif action == "restart":
            if service_id == "nav_stack":
                ros_bridge.on_nav_stack_stopped()
            res = service_mgr.restart(service_id)
            if service_id == "nav_stack":
                ros_bridge.sync_nav_running(True)
        else:
            return jsonify({"error": f"Unknown action: {action}"}), 400
        return jsonify({**res, "services": service_mgr.list_services()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/services/<service_id>/logs")
def api_service_logs(service_id: str):
    tail = request.args.get("tail", default=80, type=int)
    return jsonify({"service": service_id, "logs": service_mgr.get_logs(service_id, tail)})


# ----------------- Mission Episodes & Tuning -----------------
@app.route("/api/missions")
def api_missions_list():
    learned = None
    learned_json = DATA_DIR / "learned_live_global_params.json"
    if learned_json.exists():
        try:
            learned = json.loads(learned_json.read_text(encoding="utf-8"))
        except Exception:
            pass
    return jsonify({"missions": ros_bridge.list_episodes(), "learned": learned})


@app.route("/api/missions/<ep_id>/replay")
def api_mission_replay(ep_id: str):
    if not re.match(r"^[A-Za-z0-9_\-]+$", ep_id):
        return jsonify({"error": "Invalid episode id"}), 400
    try:
        return jsonify(ros_bridge.get_episode_replay(ep_id))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/api/missions/<ep_id>", methods=["DELETE"])
def api_mission_delete(ep_id: str):
    if not re.match(r"^[A-Za-z0-9_\-]+$", ep_id):
        return jsonify({"error": "Invalid episode id"}), 400
    if ros_bridge.delete_episode(ep_id):
        return jsonify({"status": "deleted", "id": ep_id})
    return jsonify({"error": "Episode not found"}), 404


@app.route("/api/missions/train", methods=["POST"])
def api_missions_train():
    try:
        return jsonify(evaluate_and_tune_missions(STUDIO_ROOT, MISSIONS_DIR))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/missions/apply", methods=["POST"])
def api_missions_apply():
    return jsonify(apply_learned_params(STUDIO_ROOT))


if __name__ == "__main__":
    port = int(os.environ.get("GO2_STUDIO_PORT", "8088"))
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)
