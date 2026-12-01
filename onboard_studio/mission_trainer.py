"""Offline mission replay parameter tuner & live parameter applier for Go2 Nav Studio."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from ros_bridge import build_ros_env_prefix


def evaluate_and_tune_missions(studio_root: Path, missions_dir: Path) -> Dict[str, Any]:
    """Evaluate candidate global A* parameter sets offline across recorded mission snapshots."""
    # Ensure pct_scan_bridge is importable whether running on Go2 or PC
    for candidate in (
        studio_root / "ros2_ws/src/integration/pct_scan_bridge",
        studio_root.parent / "src/integration/pct_scan_bridge",
    ):
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))

    from pct_scan_bridge.live_global_planner import Global2DOccupancyMapper, plan_global_route

    ep_dirs = sorted(missions_dir.glob("ep_*"))
    snapshots = []
    stats = {"total": 0, "success": 0, "failed": 0, "canceled": 0}
    for d in ep_dirs:
        meta_p = d / "episode_meta.json"
        snap_p = d / "costmap_snapshot.npz"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        stats["total"] += 1
        out = meta.get("outcome", "")
        if out == "SUCCESS":
            stats["success"] += 1
        elif out in ("CANCELED", "PREEMPTED"):
            stats["canceled"] += 1
        else:
            stats["failed"] += 1
        if snap_p.exists() and meta.get("start_xy") and meta.get("goal_xy"):
            snapshots.append((meta, snap_p))

    if not snapshots:
        return {
            "status": "empty",
            "message": "暂无包含代价图快照的历史任务包，请先在导航页开启自动录包并执行 1 次选点导航",
            "stats": stats,
        }

    candidates = [
        {"name": "标准均衡", "robot_radius": 0.28, "preferred_clearance": 0.60, "clearance_weight": 2.4, "unknown_cost_weight": 2.6},
        {"name": "家具高安全居中", "robot_radius": 0.30, "preferred_clearance": 0.70, "clearance_weight": 3.0, "unknown_cost_weight": 2.8},
        {"name": "窄门增强通行", "robot_radius": 0.24, "preferred_clearance": 0.50, "clearance_weight": 1.8, "unknown_cost_weight": 2.4},
        {"name": "积极探索绕行", "robot_radius": 0.27, "preferred_clearance": 0.58, "clearance_weight": 2.2, "unknown_cost_weight": 1.8},
    ]

    results = []
    for cfg in candidates:
        passed = 0
        total_len = 0.0
        min_clr_acc = 0.0
        ep_evals = []
        for meta, snap_p in snapshots:
            npz = np.load(snap_p)
            grid = npz["grid"]
            w, h, res, ox, oy = npz["meta"].tolist()
            mapper = Global2DOccupancyMapper(
                map_size_m=w * res,
                resolution=res,
                origin_x=ox,
                origin_y=oy,
            )
            mapper.observed = grid >= 0
            mapper.log_odds[grid >= 50] = 2.2
            mapper.log_odds[(grid >= 0) & (grid < 50)] = -1.5

            start_xy = tuple(meta["start_xy"])
            goal_xy = tuple(meta["goal_xy"])
            route, mode = plan_global_route(
                mapper,
                start_xy,
                goal_xy,
                robot_radius_m=cfg["robot_radius"],
                preferred_clearance_m=cfg["preferred_clearance"],
                clearance_weight=cfg["clearance_weight"],
                unknown_cost_weight=cfg["unknown_cost_weight"],
            )
            ok = route is not None and len(route) >= 2
            plen = 0.0
            r_clr = 0.0
            if ok:
                passed += 1
                for i in range(len(route) - 1):
                    plen += math.hypot(route[i + 1][0] - route[i][0], route[i + 1][1] - route[i][1])
                from scipy.ndimage import distance_transform_edt

                occ = mapper.observed & (mapper.log_odds > 0.55)
                edt_m = distance_transform_edt(~occ) * res
                clrs = []
                for x, y in route:
                    ix, iy = mapper.world_to_grid(x, y)
                    if mapper.in_bounds(ix, iy):
                        clrs.append(float(edt_m[iy, ix]))
                r_clr = min(clrs) if clrs else 0.5
                total_len += plen
                min_clr_acc += r_clr
            ep_evals.append({"id": meta["id"], "orig": meta["outcome"], "pass": ok, "mode": mode, "len_m": round(plen, 2)})

        pass_rate = passed / len(snapshots)
        avg_clr = (min_clr_acc / passed) if passed > 0 else 0.0
        avg_len = (total_len / passed) if passed > 0 else 99.0
        score = pass_rate * 100.0 + min(avg_clr, 0.8) * 18.0 - 0.5 * avg_len
        results.append(
            {
                "config": cfg,
                "pass_count": passed,
                "total_tested": len(snapshots),
                "pass_rate_pct": round(pass_rate * 100.0, 1),
                "avg_min_clearance_m": round(avg_clr, 3),
                "avg_path_len_m": round(avg_len, 2),
                "score": round(score, 2),
                "episodes": ep_evals,
            }
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    best = results[0]
    data_dir = studio_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    learned_json = data_dir / "learned_live_global_params.json"
    learned_yaml = data_dir / "learned_live_global_params.yaml"

    summary = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stats": stats,
        "best_config": best["config"],
        "best_pass_rate_pct": best["pass_rate_pct"],
        "best_avg_clearance_m": best["avg_min_clearance_m"],
        "all_candidates": results,
    }
    learned_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    yaml_doc = {
        "live_global_planner": {
            "ros__parameters": {
                "robot_radius": float(best["config"]["robot_radius"]),
                "preferred_clearance": float(best["config"]["preferred_clearance"]),
                "clearance_weight": float(best["config"]["clearance_weight"]),
                "unknown_cost_weight": float(best["config"]["unknown_cost_weight"]),
            }
        }
    }
    learned_yaml.write_text(yaml.safe_dump(yaml_doc, sort_keys=False), encoding="utf-8")
    return summary


def apply_learned_params(studio_root: Path) -> Dict[str, Any]:
    """Hot-apply learned parameters to the running onboard /live_global_planner node."""
    learned_json = studio_root / "data" / "learned_live_global_params.json"
    if not learned_json.exists():
        return {"status": "error", "message": "尚未执行寻优训练，请先点击【开始寻优训练】"}
    data = json.loads(learned_json.read_text(encoding="utf-8"))
    cfg = data["best_config"]
    env_prefix = build_ros_env_prefix(studio_root)
    prefix = f"{env_prefix} && " if env_prefix else ""

    applied: List[str] = []
    failed: List[str] = []
    for k in ("robot_radius", "preferred_clearance", "clearance_weight", "unknown_cost_weight"):
        cmd = f"{prefix}ros2 param set /live_global_planner {k} {float(cfg[k])}"
        try:
            res = subprocess.run(cmd, shell=True, executable="/bin/bash", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=6.0)
            if res.returncode == 0:
                applied.append(f"{k}={cfg[k]}")
            else:
                failed.append(f"{k}: {(res.stderr or res.stdout).strip()}")
        except Exception as exc:
            failed.append(f"{k}: {exc}")

    return {
        "status": "applied" if applied else "saved_for_next_launch",
        "applied": applied,
        "failed": failed,
        "yaml_path": str(studio_root / "data" / "learned_live_global_params.yaml"),
        "config": cfg,
    }
