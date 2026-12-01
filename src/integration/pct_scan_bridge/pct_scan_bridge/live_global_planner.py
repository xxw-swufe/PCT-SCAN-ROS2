"""Live mapless global 2-D occupancy mapper and A*/frontier replanner for SCAN.

Builds a persistent (non-forgetting) 2-D occupancy grid from live registered
world-frame point clouds (e.g. /go2_real/cloud_world or Point-LIO/FAST-LIO
/cloud_registered) and odometry, plans clearance-aware global A* / frontier
detour paths around large dead-ends or walls, and feeds nav_msgs/Path updates
to SCAN's /pct_path (initial_path) in navi_mode=3 (REFERENCE_PATH).
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.ndimage import distance_transform_edt, label
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Empty
from visualization_msgs.msg import Marker

try:
    from sensor_msgs_py import point_cloud2 as _sensor_pc2
except ImportError:
    _sensor_pc2 = None


def read_xyz_from_pointcloud2(msg: PointCloud2) -> np.ndarray:
    """Fast ROS 2 Foxy + Humble compatible XYZ float32 extractor from PointCloud2."""
    n = int(msg.width) * int(msg.height)
    if n <= 0 or msg.point_step < 12:
        return np.zeros((0, 3), dtype=np.float32)
    offsets = {f.name: int(f.offset) for f in msg.fields}
    if "x" in offsets and "y" in offsets and "z" in offsets:
        ox, oy, oz = offsets["x"], offsets["y"], offsets["z"]
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        if len(raw) >= n * msg.point_step:
            rows = raw[: n * msg.point_step].reshape(n, msg.point_step)
            if oy == ox + 4 and oz == ox + 8:
                xyz = np.frombuffer(
                    np.ascontiguousarray(rows[:, ox : ox + 12]), dtype=np.float32
                ).reshape(n, 3)
            else:
                x = np.frombuffer(np.ascontiguousarray(rows[:, ox : ox + 4]), dtype=np.float32)
                y = np.frombuffer(np.ascontiguousarray(rows[:, oy : oy + 4]), dtype=np.float32)
                z = np.frombuffer(np.ascontiguousarray(rows[:, oz : oz + 4]), dtype=np.float32)
                xyz = np.column_stack((x, y, z))
            finite = np.isfinite(xyz).all(axis=1)
            return xyz[finite]
    if _sensor_pc2 is not None:
        pts = _sensor_pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        if pts.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if pts.dtype.names is not None:
            return np.column_stack([pts["x"], pts["y"], pts["z"]]).astype(np.float32)
        return np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    return np.zeros((0, 3), dtype=np.float32)

try:
    from scan_planner_msgs.msg import Bspline
except ImportError:
    Bspline = None


class Global2DOccupancyMapper:
    """Persistent world-frame 2-D log-odds occupancy grid with raycast clearing."""

    def __init__(
        self,
        map_size_m: float = 40.0,
        resolution: float = 0.10,
        origin_x: float = -20.0,
        origin_y: float = -20.0,
        obs_min_z: float = 0.15,
        obs_max_z: float = 0.85,
        max_ray_m: float = 5.0,
        sensor_height_m: float = 0.38,
    ) -> None:
        self.resolution = float(resolution)
        self.width = int(round(map_size_m / self.resolution))
        self.height = int(round(map_size_m / self.resolution))
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.obs_min_z = float(obs_min_z)
        self.obs_max_z = float(obs_max_z)
        self.max_ray_m = float(max_ray_m)
        self.sensor_height_m = float(sensor_height_m)

        # Indexing convention: [iy, ix] matching OccupancyGrid row-major data
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self.observed = np.zeros((self.height, self.width), dtype=bool)
        self.trap_penalty = np.zeros((self.height, self.width), dtype=np.float32)

    def reset(self) -> None:
        self.log_odds.fill(0.0)
        self.observed.fill(False)
        self.trap_penalty.fill(0.0)

    def add_trap_zone(self, wx: float, wy: float, radius_m: float = 0.80, penalty: float = 24.0) -> None:
        """Mark a local cluttered/dead-end pocket with high A* traversal penalty."""
        cx, cy = self.world_to_grid(wx, wy)
        r_cells = max(1, int(round(radius_m / self.resolution)))
        y0, y1 = max(0, cy - r_cells), min(self.height, cy + r_cells + 1)
        x0, x1 = max(0, cx - r_cells), min(self.width, cx + r_cells + 1)
        if y0 >= y1 or x0 >= x1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist_m = np.hypot(xx - cx, yy - cy) * self.resolution
        inside = dist_m <= radius_m
        falloff = np.clip(1.0 - 0.5 * (dist_m / max(1e-3, radius_m)), 0.5, 1.0)
        patch = self.trap_penalty[y0:y1, x0:x1]
        patch[inside] = np.minimum(60.0, np.maximum(patch[inside], penalty * falloff[inside]))

    def add_hard_obstacle(self, wx: float, wy: float, radius_m: float = 0.26) -> None:
        """Stamp a hard occupied patch (e.g., when physical contact/stall hits a LiDAR-blind overhang)."""
        cx, cy = self.world_to_grid(wx, wy)
        r_cells = max(1, int(round(radius_m / self.resolution)))
        y0, y1 = max(0, cy - r_cells), min(self.height, cy + r_cells + 1)
        x0, x1 = max(0, cx - r_cells), min(self.width, cx + r_cells + 1)
        if y0 >= y1 or x0 >= x1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist_m = np.hypot(xx - cx, yy - cy) * self.resolution
        inside = dist_m <= radius_m
        self.observed[y0:y1, x0:x1][inside] = True
        self.log_odds[y0:y1, x0:x1][inside] = 2.2

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(math.floor((x - self.origin_x) / self.resolution))
        iy = int(math.floor((y - self.origin_y) / self.resolution))
        return ix, iy

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.width and 0 <= iy < self.height

    def grid_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        x = self.origin_x + (ix + 0.5) * self.resolution
        y = self.origin_y + (iy + 0.5) * self.resolution
        return x, y

    def update_scan(self, pts_world: np.ndarray, robot_x: float, robot_y: float, robot_z: float) -> None:
        if pts_world.size == 0:
            return

        floor_z = robot_z - self.sensor_height_m
        dx = pts_world[:, 0] - robot_x
        dy = pts_world[:, 1] - robot_y
        ranges = np.hypot(dx, dy)
        z_rel = pts_world[:, 2] - floor_z

        valid = np.isfinite(ranges) & np.isfinite(z_rel) & (ranges >= 0.22) & (ranges <= self.max_ray_m + 1.5)
        if not np.any(valid):
            return

        pts_v = pts_world[valid]
        dx = dx[valid]
        dy = dy[valid]
        ranges = ranges[valid]
        z_rel = z_rel[valid]

        obs_mask = (z_rel >= self.obs_min_z) & (z_rel <= self.obs_max_z)
        ray_mask = z_rel <= self.obs_max_z

        # Polar sector raycast clearing across 360 sectors (1 deg/sector) with neighbor guard
        # and near-field overhang protection so floor rays passing UNDER overhanging chair seats
        # or tables inside Go2 L1's close/upper FOV blind cone NEVER erase previously mapped obstacles.
        if np.any(ray_mask):
            n_bins = 360
            angles = np.arctan2(dy[ray_mask], dx[ray_mask])
            bins = np.floor((angles + math.pi) / (2.0 * math.pi) * n_bins).astype(np.int32)
            bins = np.clip(bins, 0, n_bins - 1)
            r_ray = ranges[ray_mask]
            is_obs_ray = obs_mask[ray_mask]

            max_clear_r = np.zeros(n_bins, dtype=np.float32)
            max_obs_clear_r = np.zeros(n_bins, dtype=np.float32)
            min_obs_r = np.full(n_bins, np.inf, dtype=np.float32)

            if np.any(is_obs_ray):
                np.minimum.at(min_obs_r, bins[is_obs_ray], r_ray[is_obs_ray])
                np.maximum.at(max_obs_clear_r, bins[is_obs_ray], np.minimum(r_ray[is_obs_ray], self.max_ray_m))
            np.maximum.at(max_clear_r, bins, np.minimum(r_ray, self.max_ray_m))

            guard_obs_r = np.minimum(min_obs_r, np.minimum(np.roll(min_obs_r, 1), np.roll(min_obs_r, -1)))
            has_obs = np.isfinite(guard_obs_r)
            clear_r = np.where(has_obs, np.minimum(guard_obs_r - 0.15, self.max_ray_m), max_clear_r - 0.10)
            obs_clear_r = np.where(has_obs, np.minimum(guard_obs_r - 0.15, self.max_ray_m), max_obs_clear_r - 0.10)
            active = clear_r > 0.20
            if np.any(active):
                active_bins = np.nonzero(active)[0]
                bin_angles = (active_bins + 0.5) / n_bins * (2.0 * math.pi) - math.pi
                step_r = np.arange(0.15, self.max_ray_m + 1e-4, self.resolution * 0.9, dtype=np.float32)
                rr = step_r[None, :]
                valid_step = rr <= clear_r[active_bins, None]
                cos_a = np.cos(bin_angles)[:, None]
                sin_a = np.sin(bin_angles)[:, None]
                cx = robot_x + rr * cos_a
                cy = robot_y + rr * sin_a
                dist_sel = np.broadcast_to(rr, cx.shape)[valid_step]
                obs_confirmed_sel = (rr <= obs_clear_r[active_bins, None])[valid_step]
                cix = np.floor((cx[valid_step] - self.origin_x) / self.resolution).astype(np.int32)
                ciy = np.floor((cy[valid_step] - self.origin_y) / self.resolution).astype(np.int32)
                in_b = (cix >= 0) & (cix < self.width) & (ciy >= 0) & (ciy < self.height)
                if np.any(in_b):
                    fx, fy = cix[in_b], ciy[in_b]
                    d_b = dist_sel[in_b]
                    obs_conf_b = obs_confirmed_sel[in_b]
                    self.observed[fy, fx] = True
                    # Protect occupied cells inside 1.45m near-field L1 overhang blind cone from
                    # being erased by floor rays passing underneath chairs/tables; beyond 1.45m
                    # allow obstacle-height rays (and gentler floor rays) to clear genuine ghosts.
                    flat = fy * self.width + fx
                    uniq, idx_u = np.unique(flat, return_index=True)
                    uy, ux = uniq // self.width, uniq % self.width
                    cur = self.log_odds[uy, ux]
                    near_overhang_zone = d_b[idx_u] < 1.45
                    has_obs_clear = obs_conf_b[idx_u]
                    dec = np.where(
                        cur > 0.25,
                        np.where(near_overhang_zone, 0.0, np.where(has_obs_clear, 0.24, 0.15)),
                        0.35,
                    ).astype(np.float32)
                    self.log_odds[uy, ux] = np.maximum(-2.5, cur - dec)

        # Mark obstacle hits (accumulated persistently in log-odds, capped to avoid permanent drift smears)
        if np.any(obs_mask):
            ox = np.floor((pts_v[obs_mask, 0] - self.origin_x) / self.resolution).astype(np.int32)
            oy = np.floor((pts_v[obs_mask, 1] - self.origin_y) / self.resolution).astype(np.int32)
            in_b = (ox >= 0) & (ox < self.width) & (oy >= 0) & (oy < self.height)
            if np.any(in_b):
                flat = np.unique(oy[in_b] * self.width + ox[in_b])
                uy, ux = flat // self.width, flat % self.width
                self.observed[uy, ux] = True
                self.log_odds[uy, ux] = np.minimum(2.2, self.log_odds[uy, ux] + 0.55)

        # Keep immediate standing center cell observed free so A* start stays valid without erasing nearby chair legs
        rix, riy = self.world_to_grid(robot_x, robot_y)
        r_cells = max(1, int(round(0.12 / self.resolution)))
        y0, y1 = max(0, riy - r_cells), min(self.height, riy + r_cells + 1)
        x0, x1 = max(0, rix - r_cells), min(self.width, rix + r_cells + 1)
        if y0 < y1 and x0 < x1:
            self.observed[y0:y1, x0:x1] = True
            self.log_odds[y0:y1, x0:x1] = np.minimum(self.log_odds[y0:y1, x0:x1], -0.4)

    def get_traversability_arrays(
        self,
        robot_radius_m: float = 0.26,
        preferred_clearance_m: float = 0.50,
        clearance_weight: float = 1.5,
        unknown_cost_weight: float = 2.6,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (occupied, unknown, traversable, step_cost) boolean/float grids."""
        occupied = self.observed & (self.log_odds > 0.55)
        unknown = ~self.observed
        # Distance transform from occupied cells (0 inside occupied)
        obs_dist_m = distance_transform_edt(~occupied) * self.resolution
        inflated_occ = obs_dist_m < robot_radius_m
        traversable = ~inflated_occ

        clearance_deficit = np.clip(1.0 - obs_dist_m / max(1e-3, preferred_clearance_m), 0.0, 1.0)
        step_cost = (
            np.ones_like(self.log_odds, dtype=np.float32)
            + clearance_weight * clearance_deficit
            + self.trap_penalty
        )
        step_cost[unknown] += unknown_cost_weight
        return occupied, unknown, traversable, step_cost

    def to_occupancy_grid_msg(self, stamp, frame_id: str = "world") -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.info.resolution = self.resolution
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.orientation.w = 1.0

        grid = np.full((self.height, self.width), -1, dtype=np.int8)
        free_mask = self.observed & (self.log_odds <= 0.55)
        occ_mask = self.observed & (self.log_odds > 0.55)
        grid[free_mask] = 0
        grid[occ_mask] = 100
        msg.data = grid.ravel().tolist()
        return msg


def _nearest_traversable_cell(
    traversable: np.ndarray,
    seed: Tuple[int, int],
    prefer: Tuple[int, int],
    max_radius_cells: int = 12,
) -> Optional[Tuple[int, int]]:
    h, w = traversable.shape
    sx, sy = seed
    if 0 <= sx < w and 0 <= sy < h and traversable[sy, sx]:
        return seed

    best = None
    best_score = 1e18
    for r in range(1, max_radius_cells + 1):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                nx, ny = sx + dx, sy + dy
                if 0 <= nx < w and 0 <= ny < h and traversable[ny, nx]:
                    score = math.hypot(dx, dy) + 0.15 * math.hypot(nx - prefer[0], ny - prefer[1])
                    if score < best_score:
                        best_score = score
                        best = (nx, ny)
        if best is not None:
            return best
    return None


def _run_astar_2d(
    traversable: np.ndarray,
    step_cost: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    max_expansions: int = 120000,
) -> Optional[List[Tuple[int, int]]]:
    h, w = traversable.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return None
    if not traversable[sy, sx] or not traversable[gy, gx]:
        return None
    if start == goal:
        return [start]

    g_score = np.full((h, w), np.inf, dtype=np.float32)
    closed = np.zeros((h, w), dtype=bool)
    parent = {}

    def heu(x: int, y: int) -> float:
        adx = abs(x - gx)
        ady = abs(y - gy)
        return 1.002 * (max(adx, ady) + 0.41421356 * min(adx, ady))

    g_score[sy, sx] = 0.0
    pq: List[Tuple[float, int, int]] = [(heu(sx, sy), sx, sy)]
    neighbors = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356),
    )

    expansions = 0
    while pq and expansions < max_expansions:
        _, cx, cy = heapq.heappop(pq)
        if closed[cy, cx]:
            continue
        if (cx, cy) == goal:
            path = [(cx, cy)]
            while (cx, cy) in parent:
                cx, cy = parent[(cx, cy)]
                path.append((cx, cy))
            path.reverse()
            return path

        closed[cy, cx] = True
        expansions += 1
        base_g = float(g_score[cy, cx])

        for ddx, ddy, dist_mul in neighbors:
            nx, ny = cx + ddx, cy + ddy
            if not (0 <= nx < w and 0 <= ny < h) or closed[ny, nx] or not traversable[ny, nx]:
                continue
            # Prevent diagonal corner-cutting across occupied/inflated corners
            if ddx != 0 and ddy != 0:
                if not (traversable[cy, nx] and traversable[ny, cx]):
                    continue
            ng = base_g + dist_mul * float(step_cost[ny, nx])
            if ng < float(g_score[ny, nx]):
                g_score[ny, nx] = ng
                parent[(nx, ny)] = (cx, cy)
                heapq.heappush(pq, (ng + heu(nx, ny), nx, ny))
    return None


def _find_best_frontier_goal(
    observed: np.ndarray,
    traversable: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    resolution: float,
) -> Optional[Tuple[int, int]]:
    """Find a 4-connected reachable free frontier cell closest in A*+goal score."""
    h, w = traversable.shape
    labels, _ = label(traversable)
    start_label = int(labels[start[1], start[0]]) if (0 <= start[0] < w and 0 <= start[1] < h) else 0
    reachable = traversable & (labels == start_label) if start_label > 0 else traversable

    known_free = observed & reachable
    unknown = ~observed
    frontier = np.zeros_like(known_free)
    frontier[1:-1, 1:-1] = known_free[1:-1, 1:-1] & (
        unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:]
    )
    fy, fx = np.nonzero(frontier)
    if len(fx) == 0:
        fy, fx = np.nonzero(known_free)
    if len(fx) == 0:
        fy, fx = np.nonzero(reachable)
    if len(fx) == 0:
        return None

    not_start = (fx != start[0]) | (fy != start[1])
    if np.any(not_start):
        fx, fy = fx[not_start], fy[not_start]

    d_goal = np.hypot(fx - goal[0], fy - goal[1]) * resolution
    d_robot = np.hypot(fx - start[0], fy - start[1]) * resolution
    for min_d in (0.40, 0.20):
        far_enough = d_robot >= min_d
        if np.any(far_enough):
            fx, fy, d_goal, d_robot = fx[far_enough], fy[far_enough], d_goal[far_enough], d_robot[far_enough]
            break
    scores = d_goal + 0.35 * d_robot
    best_i = int(np.argmin(scores))
    return int(fx[best_i]), int(fy[best_i])


def plan_global_route(
    mapper: Global2DOccupancyMapper,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    robot_radius_m: float = 0.26,
    preferred_clearance_m: float = 0.50,
    clearance_weight: float = 1.5,
    unknown_cost_weight: float = 2.6,
) -> Tuple[Optional[List[Tuple[float, float]]], str]:
    """Plan a persistent-map 2-D A* route, falling back to frontier exploration."""
    _, _, traversable, step_cost = mapper.get_traversability_arrays(
        robot_radius_m=robot_radius_m,
        preferred_clearance_m=preferred_clearance_m,
        clearance_weight=clearance_weight,
        unknown_cost_weight=unknown_cost_weight,
    )
    raw_start = mapper.world_to_grid(start_xy[0], start_xy[1])
    raw_goal = mapper.world_to_grid(goal_xy[0], goal_xy[1])
    if not mapper.in_bounds(*raw_start) or not mapper.in_bounds(*raw_goal):
        return None, "out_of_bounds"

    start_cell = _nearest_traversable_cell(traversable, raw_start, raw_goal, max_radius_cells=12)
    if start_cell is None:
        return None, "start_trapped"

    goal_cell = _nearest_traversable_cell(traversable, raw_goal, raw_start, max_radius_cells=10)
    mode = "direct_astar"
    grid_path = None
    if goal_cell is not None:
        grid_path = _run_astar_2d(traversable, step_cost, start_cell, goal_cell)

    if grid_path is None:
        frontier_cell = _find_best_frontier_goal(
            mapper.observed, traversable, start_cell, raw_goal, mapper.resolution
        )
        if frontier_cell is not None:
            grid_path = _run_astar_2d(traversable, step_cost, start_cell, frontier_cell)
            mode = "frontier_explore"

    if grid_path is None or len(grid_path) < 2:
        return None, "no_path"

    world_pts = [start_xy]
    for ix, iy in grid_path[1:-1]:
        world_pts.append(mapper.grid_to_world(ix, iy))
    if mode == "direct_astar" and goal_cell == raw_goal:
        world_pts.append(goal_xy)
    else:
        world_pts.append(mapper.grid_to_world(*grid_path[-1]))
    return world_pts, mode


def downsample_waypoints(pts: List[Tuple[float, float]], spacing_m: float = 0.35) -> List[Tuple[float, float]]:
    if len(pts) <= 2:
        return list(pts)
    out = [pts[0]]
    lx, ly = pts[0]
    for x, y in pts[1:-1]:
        if math.hypot(x - lx, y - ly) >= spacing_m:
            out.append((x, y))
            lx, ly = x, y
    if math.hypot(pts[-1][0] - out[-1][0], pts[-1][1] - out[-1][1]) < 0.15 and len(out) >= 2:
        out[-1] = pts[-1]
    else:
        out.append(pts[-1])
    return out


class LiveGlobalPlannerNode(Node):
    """ROS 2 node tying live registered cloud + odom to persistent global A* -> /pct_path."""

    def __init__(self) -> None:
        super().__init__("live_global_planner")

        self.declare_parameter("cloud_topic", "/go2_real/cloud_world")
        self.declare_parameter("odom_topic", "/go2_real/odom")
        self.declare_parameter("goal_topic", "/move_base_simple/goal")
        self.declare_parameter("path_topic", "/pct_path")
        self.declare_parameter("map_topic", "/global_costmap")
        self.declare_parameter("frame_id", "world")
        self.declare_parameter("map_size_m", 40.0)
        self.declare_parameter("resolution", 0.10)
        self.declare_parameter("robot_radius", 0.26)
        self.declare_parameter("preferred_clearance", 0.50)
        self.declare_parameter("clearance_weight", 1.5)
        self.declare_parameter("unknown_cost_weight", 2.6)
        self.declare_parameter("obs_min_z", 0.15)
        self.declare_parameter("obs_max_z", 0.85)
        self.declare_parameter("max_ray_m", 5.0)
        self.declare_parameter("sensor_height", 0.38)
        self.declare_parameter("goal_tolerance", 0.35)
        self.declare_parameter("replan_interval_s", 1.0)

        cloud_topic = self.get_parameter("cloud_topic").value
        odom_topic = self.get_parameter("odom_topic").value
        goal_topic = self.get_parameter("goal_topic").value
        path_topic = self.get_parameter("path_topic").value
        map_topic = self.get_parameter("map_topic").value
        self.frame_id = self.get_parameter("frame_id").value

        map_size = float(self.get_parameter("map_size_m").value)
        res = float(self.get_parameter("resolution").value)
        self.robot_radius = float(self.get_parameter("robot_radius").value)
        self.preferred_clearance = float(self.get_parameter("preferred_clearance").value)
        self.clearance_weight = float(self.get_parameter("clearance_weight").value)
        self.unknown_cost_weight = float(self.get_parameter("unknown_cost_weight").value)
        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)
        self.replan_interval_s = float(self.get_parameter("replan_interval_s").value)

        self.mapper = Global2DOccupancyMapper(
            map_size_m=map_size,
            resolution=res,
            origin_x=-0.5 * map_size,
            origin_y=-0.5 * map_size,
            obs_min_z=float(self.get_parameter("obs_min_z").value),
            obs_max_z=float(self.get_parameter("obs_max_z").value),
            max_ray_m=float(self.get_parameter("max_ray_m").value),
            sensor_height_m=float(self.get_parameter("sensor_height").value),
        )

        self.odom_xyz: Optional[Tuple[float, float, float]] = None
        self.odom_yaw: float = 0.0
        self.goal_xy: Optional[Tuple[float, float]] = None
        self.active_route: Optional[List[Tuple[float, float]]] = None
        self.active_mode: str = ""
        self.last_cloud_update = 0.0
        self.last_replan_time = 0.0
        self.last_path_pub_time = 0.0
        self.last_bspline_time = 0.0
        self.goal_dirty = False
        self.force_replan = False
        self.progress_anchor_xy: Optional[Tuple[float, float]] = None
        self.progress_anchor_time = 0.0
        self.last_trap_mark_time = 0.0
        self._last_estop_xy: Optional[Tuple[float, float]] = None
        self._last_estop_time = 0.0

        sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        path_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.create_subscription(Odometry, odom_topic, self._on_odom, sensor_qos)
        self.create_subscription(PointCloud2, cloud_topic, self._on_cloud, sensor_qos)
        self.create_subscription(PoseStamped, goal_topic, self._on_goal, 10)
        self.create_subscription(Empty, "/planning/cancel", self._on_cancel, 10)
        self.create_subscription(Empty, "/global_costmap/reset", self._on_reset_map, 10)
        self.create_subscription(Empty, "/planning/contact_stall", self._on_contact_stall, 10)
        if Bspline is not None:
            self.create_subscription(Bspline, "/planning/bspline", self._on_bspline, 10)

        self.path_pub = self.create_publisher(Path, path_topic, path_qos)
        self.map_pub = self.create_publisher(OccupancyGrid, map_topic, path_qos)
        self.goal_marker_pub = self.create_publisher(Marker, "/live_global_goal", path_qos)

        self.create_timer(0.25, self._plan_timer_cb)
        self.create_timer(0.50, self._map_timer_cb)
        self.add_on_set_parameters_callback(self._on_params_changed)
        self.get_logger().info(
            f"LiveGlobalPlanner ready (cloud={cloud_topic}, odom={odom_topic}, "
            f"goal={goal_topic} -> {path_topic}, grid={self.mapper.width}x{self.mapper.height} @ {res:.2f}m)"
        )

    def _reset_map_state(self, reason: str) -> None:
        self.mapper.reset()
        self.active_route = None
        self.active_mode = ""
        if self.goal_xy is not None:
            self.goal_dirty = True
        self.map_pub.publish(self.mapper.to_occupancy_grid_msg(self.get_clock().now().to_msg(), self.frame_id))
        self.get_logger().warn(f"Cleared persistent global map ({reason})")

    def _on_reset_map(self, _msg: Empty) -> None:
        self._reset_map_state("manual /global_costmap/reset")

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        nx, ny, nz = float(p.x), float(p.y), float(p.z)
        if self.odom_xyz is not None and math.hypot(nx - self.odom_xyz[0], ny - self.odom_xyz[1]) > 2.5:
            self._reset_map_state("odom jump > 2.5m")
        self.odom_xyz = (nx, ny, nz)
        self.odom_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    def _on_contact_stall(self, _msg: Empty) -> None:
        """Stamp a hard obstacle right ahead of Go2 when controller detects physical collision/wedge."""
        if self.odom_xyz is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if (now - self.last_trap_mark_time) < 1.8:
            return
        rx, ry, _ = self.odom_xyz
        ox = rx + 0.48 * math.cos(self.odom_yaw)
        oy = ry + 0.48 * math.sin(self.odom_yaw)
        self.mapper.add_hard_obstacle(ox, oy, radius_m=0.26)
        self.mapper.add_trap_zone(ox, oy, radius_m=0.85, penalty=36.0)
        self.last_trap_mark_time = now
        self.progress_anchor_xy = (rx, ry)
        self.progress_anchor_time = now
        self.force_replan = True
        self.map_pub.publish(self.mapper.to_occupancy_grid_msg(self.get_clock().now().to_msg(), self.frame_id))
        self.get_logger().warn(
            f"Physical contact/stall reported -> stamped virtual obstacle at ({ox:.2f}, {oy:.2f}) and forcing detour replan"
        )

    def _on_cloud(self, msg: PointCloud2) -> None:
        if self.odom_xyz is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_cloud_update < 0.10:
            return
        self.last_cloud_update = now

        xyz = read_xyz_from_pointcloud2(msg)
        if xyz.size == 0:
            return

        self.mapper.update_scan(xyz, self.odom_xyz[0], self.odom_xyz[1], self.odom_xyz[2])

    def _on_goal(self, msg: PoseStamped) -> None:
        gx, gy = float(msg.pose.position.x), float(msg.pose.position.y)
        self.goal_xy = (gx, gy)
        self.goal_dirty = True
        self.force_replan = False
        now = self.get_clock().now().nanoseconds * 1e-9
        self.progress_anchor_xy = (self.odom_xyz[0], self.odom_xyz[1]) if self.odom_xyz else None
        self.progress_anchor_time = now
        self._publish_goal_marker(gx, gy)
        self.get_logger().info(f"Received 2D Goal Pose: ({gx:.2f}, {gy:.2f})")

    def _on_cancel(self, _msg: Empty) -> None:
        self.goal_xy = None
        self.active_route = None
        self.active_mode = ""
        self.goal_dirty = False
        self.force_replan = False
        self.progress_anchor_xy = None
        self.get_logger().warn("Received /planning/cancel -> cleared global goal")

    def _mark_ahead_as_trap(self, reason: str, radius_m: float = 0.80, penalty: float = 24.0) -> None:
        if self.odom_xyz is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        rx, ry, _ = self.odom_xyz
        targets: List[Tuple[float, float]] = []
        if self.active_route is not None and len(self.active_route) >= 2:
            rem = self._remaining_route(self.active_route)
            for want_d in (0.75, 1.35):
                acc = 0.0
                for i in range(len(rem) - 1):
                    seg = math.hypot(rem[i + 1][0] - rem[i][0], rem[i + 1][1] - rem[i][1])
                    if acc + seg >= want_d and seg > 1e-3:
                        u = (want_d - acc) / seg
                        targets.append((
                            rem[i][0] + u * (rem[i + 1][0] - rem[i][0]),
                            rem[i][1] + u * (rem[i + 1][1] - rem[i][1]),
                        ))
                        break
                    acc += seg
        if not targets and self.goal_xy is not None:
            dx, dy = self.goal_xy[0] - rx, self.goal_xy[1] - ry
            d = math.hypot(dx, dy)
            if d > 0.2:
                step = min(0.85, 0.5 * d)
                targets.append((rx + dx / d * step, ry + dy / d * step))
        for tx, ty in targets:
            self.mapper.add_trap_zone(tx, ty, radius_m=radius_m, penalty=penalty)
        self.last_trap_mark_time = now
        self.force_replan = True
        if targets:
            self.get_logger().warn(
                f"Marked dead-end trap zone ({reason}) near ({targets[0][0]:.2f}, {targets[0][1]:.2f}); forcing detour replan"
            )

    def _on_bspline(self, msg) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        self.last_bspline_time = now
        if getattr(msg, "traj_id", 0) < 0 and self.goal_xy is not None and self.odom_xyz is not None:
            rx, ry, _ = self.odom_xyz
            is_repeat = (
                self._last_estop_xy is not None
                and (now - self._last_estop_time) <= 6.0
                and math.hypot(rx - self._last_estop_xy[0], ry - self._last_estop_xy[1]) <= 0.80
            )
            self._last_estop_xy = (rx, ry)
            self._last_estop_time = now
            if is_repeat and (now - self.last_trap_mark_time) >= 3.5:
                self._mark_ahead_as_trap("repeated SCAN emergency stops", radius_m=0.75, penalty=22.0)

    def _on_params_changed(self, params):
        from rcl_interfaces.msg import SetParametersResult
        for p in params:
            if p.name in ("robot_radius", "preferred_clearance", "clearance_weight", "unknown_cost_weight"):
                setattr(self, p.name, float(p.value))
                self.get_logger().info(f"Updated param {p.name}={float(p.value):.3f}")
        return SetParametersResult(successful=True)

    def _publish_goal_marker(self, gx: float, gy: float) -> None:
        m = Marker()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.frame_id
        m.ns = "live_global_goal"
        m.id = 0
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = gx
        m.pose.position.y = gy
        m.pose.position.z = 0.35
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.32
        m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.9, 1.0, 0.9
        self.goal_marker_pub.publish(m)

    def _remaining_route(self, route: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if self.odom_xyz is None or len(route) < 2:
            return route
        rx, ry, _ = self.odom_xyz
        best_i = min(range(len(route)), key=lambda i: (route[i][0] - rx) ** 2 + (route[i][1] - ry) ** 2)
        return route[best_i:] if best_i < len(route) - 1 else route[-2:]

    def _estimate_route_cost(self, step_cost: np.ndarray, route: List[Tuple[float, float]]) -> float:
        if len(route) < 2:
            return 0.0
        total = 0.0
        step = max(0.05, self.mapper.resolution)
        for i in range(len(route) - 1):
            x0, y0 = route[i]
            x1, y1 = route[i + 1]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            n = max(1, int(math.ceil(seg_len / step)))
            ds = seg_len / n
            for k in range(1, n + 1):
                u = k / n
                ix, iy = self.mapper.world_to_grid(x0 + u * (x1 - x0), y0 + u * (y1 - y0))
                c = float(step_cost[iy, ix]) if self.mapper.in_bounds(ix, iy) else 5.0
                total += ds * c
        return total

    def _route_blocked(
        self,
        route: List[Tuple[float, float]],
        traversable: Optional[np.ndarray] = None,
        max_lookahead_m: Optional[float] = None,
    ) -> bool:
        if len(route) < 2:
            return True
        if traversable is None:
            _, _, traversable, _ = self.mapper.get_traversability_arrays(
                robot_radius_m=self.robot_radius,
                preferred_clearance_m=self.preferred_clearance,
                clearance_weight=self.clearance_weight,
                unknown_cost_weight=self.unknown_cost_weight,
            )
        rx, ry, _ = self.odom_xyz
        rem = self._remaining_route(route)
        acc = 0.0
        for i in range(1, len(rem)):
            x, y = rem[i]
            acc += math.hypot(x - rem[i - 1][0], y - rem[i - 1][1])
            if max_lookahead_m is not None and acc > max_lookahead_m:
                break
            if math.hypot(x - rx, y - ry) < 0.30:
                continue
            ix, iy = self.mapper.world_to_grid(x, y)
            if self.mapper.in_bounds(ix, iy) and not traversable[iy, ix]:
                return True
        return False

    def _route_changed(self, old_route: Optional[List[Tuple[float, float]]], new_route: List[Tuple[float, float]]) -> bool:
        if old_route is None or len(old_route) < 2:
            return True
        if math.hypot(old_route[-1][0] - new_route[-1][0], old_route[-1][1] - new_route[-1][1]) > 0.45:
            return True
        old_arr = np.asarray(old_route, dtype=np.float64)
        max_dev = 0.0
        for pt in new_route:
            d = float(np.min(np.hypot(old_arr[:, 0] - pt[0], old_arr[:, 1] - pt[1])))
            if d > max_dev:
                max_dev = d
        return max_dev > 0.80

    def _map_timer_cb(self) -> None:
        if not np.any(self.mapper.observed):
            return
        self.map_pub.publish(self.mapper.to_occupancy_grid_msg(self.get_clock().now().to_msg(), self.frame_id))

    def _plan_timer_cb(self) -> None:
        if self.odom_xyz is None or self.goal_xy is None:
            return

        rx, ry, _ = self.odom_xyz
        gx, gy = self.goal_xy
        dist_goal = math.hypot(gx - rx, gy - ry)
        if dist_goal <= self.goal_tolerance:
            if self.goal_dirty:
                self.get_logger().info(f"Already within goal_tolerance ({dist_goal:.2f}m <= {self.goal_tolerance:.2f}m)")
                self.goal_dirty = False
            self.active_route = None
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        # Dead-end / slow chair-shoving detector: if progress stays <0.45m for >=3.8s, penalize ahead and detour
        if self.progress_anchor_xy is None:
            self.progress_anchor_xy = (rx, ry)
            self.progress_anchor_time = now
        elif math.hypot(rx - self.progress_anchor_xy[0], ry - self.progress_anchor_xy[1]) >= 0.45:
            self.progress_anchor_xy = (rx, ry)
            self.progress_anchor_time = now
        elif dist_goal > 0.80 and (now - self.progress_anchor_time) >= 3.8 and (now - self.last_trap_mark_time) >= 3.5:
            self._mark_ahead_as_trap("dead-end/shoving stall > 3.8s", radius_m=0.85, penalty=30.0)
            self.progress_anchor_time = now

        _, _, traversable, step_cost = self.mapper.get_traversability_arrays(
            robot_radius_m=self.robot_radius,
            preferred_clearance_m=self.preferred_clearance,
            clearance_weight=self.clearance_weight,
            unknown_cost_weight=self.unknown_cost_weight,
        )
        blocked_near = self.active_route is not None and self._route_blocked(
            self.active_route, traversable, max_lookahead_m=1.6
        )
        blocked_any = blocked_near or (
            self.active_route is not None and self._route_blocked(self.active_route, traversable)
        )
        near_frontier_end = (
            self.active_route is not None
            and self.active_mode == "frontier_explore"
            and math.hypot(self.active_route[-1][0] - rx, self.active_route[-1][1] - ry) < 0.65
        )
        periodic_due = (now - self.last_replan_time) >= self.replan_interval_s

        idle_retrigger = (
            Bspline is not None
            and self.active_route is not None
            and (now - self.last_path_pub_time) > 3.5
            and (now - self.last_bspline_time) > 3.5
        )
        if not (self.goal_dirty or self.force_replan or blocked_any or near_frontier_end or periodic_due or idle_retrigger):
            return

        raw_route, mode = plan_global_route(
            self.mapper,
            (rx, ry),
            (gx, gy),
            robot_radius_m=self.robot_radius,
            preferred_clearance_m=self.preferred_clearance,
            clearance_weight=self.clearance_weight,
            unknown_cost_weight=self.unknown_cost_weight,
        )
        self.last_replan_time = now
        if raw_route is None:
            self.get_logger().warn(f"Global replanner could not find route ({mode}); waiting for new cloud/goal")
            self.goal_dirty = False
            self.force_replan = False
            return

        waypoints = downsample_waypoints(raw_route, spacing_m=0.35)
        if len(waypoints) < 2 or math.hypot(waypoints[-1][0] - waypoints[0][0], waypoints[-1][1] - waypoints[0][1]) < 0.20:
            self.goal_dirty = False
            self.force_replan = False
            return

        urgent = self.goal_dirty or self.force_replan or blocked_near or near_frontier_end or idle_retrigger or (
            mode == "direct_astar" and self.active_mode != "direct_astar"
        )
        if not urgent and self.active_route is not None:
            # Cooldown prevents rapid left<->right oscillation on thin far obstacles
            if (now - self.last_path_pub_time) < 1.5:
                self.goal_dirty = False
                return
            if not blocked_any:
                if not self._route_changed(self.active_route, waypoints):
                    self.goal_dirty = False
                    return
                rem_route = self._remaining_route(self.active_route)
                old_cost = self._estimate_route_cost(step_cost, rem_route)
                new_cost = self._estimate_route_cost(step_cost, waypoints)
                if old_cost > 1e-3 and new_cost >= 0.78 * old_cost:
                    self.goal_dirty = False
                    return

        self._publish_path(waypoints)
        self.active_route = waypoints
        self.active_mode = mode
        self.last_path_pub_time = now
        self.get_logger().info(
            f"Published global path [{mode}] ({len(waypoints)} pts) -> ({waypoints[-1][0]:.2f}, {waypoints[-1][1]:.2f})"
        )
        self.goal_dirty = False
        self.force_replan = False

    def _publish_path(self, waypoints: List[Tuple[float, float]]) -> None:
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        for i, (wx, wy) in enumerate(waypoints):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position = Point(x=float(wx), y=float(wy), z=0.0)
            if i + 1 < len(waypoints):
                yaw = math.atan2(waypoints[i + 1][1] - wy, waypoints[i + 1][0] - wx)
            elif i > 0:
                yaw = math.atan2(wy - waypoints[i - 1][1], wx - waypoints[i - 1][0])
            else:
                yaw = 0.0
            ps.pose.orientation.z = math.sin(0.5 * yaw)
            ps.pose.orientation.w = math.cos(0.5 * yaw)
            msg.poses.append(ps)
        self.path_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LiveGlobalPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
