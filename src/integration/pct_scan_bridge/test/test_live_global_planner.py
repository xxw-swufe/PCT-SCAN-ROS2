"""Unit tests for the live persistent global mapper and A*/frontier explorer."""

import math
import numpy as np

from pct_scan_bridge.live_global_planner import (
    Global2DOccupancyMapper,
    downsample_waypoints,
    plan_global_route,
)


def _u_trap_cloud() -> np.ndarray:
    """Create a 4 m deep U-trap blocking +x at x=2.0 with opening only at x<=-1.5."""
    pts = []
    # Front wall at x = 2.0, y in [-1.5, 1.5]
    for y in np.linspace(-1.5, 1.5, 61):
        for z in np.linspace(0.2, 0.7, 6):
            pts.append((2.0, y, z))
    # Top/bottom side walls x in [-1.5, 2.0], y = +-1.5
    for x in np.linspace(-1.5, 2.0, 71):
        for z in np.linspace(0.2, 0.7, 6):
            pts.append((x, 1.5, z))
            pts.append((x, -1.5, z))
    # Floor points inside the U-trap so raycasting marks corridor free
    for x in np.linspace(-1.4, 1.8, 30):
        for y in np.linspace(-1.3, 1.3, 24):
            pts.append((x, y, 0.0))
    return np.asarray(pts, dtype=np.float32)


def test_persistent_map_and_u_trap_escape():
    mapper = Global2DOccupancyMapper(map_size_m=24.0, resolution=0.10, origin_x=-12.0, origin_y=-12.0)
    cloud = _u_trap_cloud()
    # Observe repeatedly so log-odds crosses threshold cleanly
    for _ in range(3):
        mapper.update_scan(cloud, robot_x=0.5, robot_y=0.0, robot_z=0.38)

    # Even after the robot backs out far away, the front wall at x=2.0 remains remembered
    mapper.update_scan(np.array([[-7.0, 0.0, 0.0]], dtype=np.float32), robot_x=-7.0, robot_y=0.0, robot_z=0.38)
    ix, iy = mapper.world_to_grid(2.0, 0.0)
    assert mapper.observed[iy, ix] and mapper.log_odds[iy, ix] > 0.55

    # From inside U-trap (0.5, 0.0) to goal behind front wall (4.0, 0.0):
    # route MUST go backwards out past x < -1.5 and around side walls!
    route, mode = plan_global_route(mapper, (0.5, 0.0), (4.0, 0.0), robot_radius_m=0.25)
    assert route is not None
    assert mode == "direct_astar"
    min_x = min(p[0] for p in route)
    max_abs_y = max(abs(p[1]) for p in route)
    assert min_x < -1.5, f"Expected escape past opening x<-1.5, got min_x={min_x:.2f}"
    assert max_abs_y > 1.6, f"Expected detour outside side wall |y|>1.6, got {max_abs_y:.2f}"
    assert math.hypot(route[-1][0] - 4.0, route[-1][1] - 0.0) < 0.2


def test_frontier_fallback_and_start_escape():
    mapper = Global2DOccupancyMapper(map_size_m=20.0, resolution=0.10, origin_x=-10.0, origin_y=-10.0)
    # Build a closed box around goal (4.0, 0.0) so direct A* to goal cannot enter,
    # plus free space to the left/up with frontier boundary
    pts = []
    for a in np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False):
        gx = 4.0 + 0.8 * math.cos(a)
        gy = 0.0 + 0.8 * math.sin(a)
        pts.append((gx, gy, 0.4))
    # Wall grazing robot start at (0.18, 0.0)
    pts.append((0.18, 0.0, 0.4))
    # Floor points around robot opening to +y and -x
    for x in np.linspace(-2.0, 1.5, 20):
        for y in np.linspace(-2.0, 2.0, 20):
            pts.append((x, y, 0.0))
    arr = np.asarray(pts, dtype=np.float32)
    for _ in range(3):
        mapper.update_scan(arr, robot_x=0.0, robot_y=0.0, robot_z=0.38)

    route, mode = plan_global_route(mapper, (0.0, 0.0), (4.0, 0.0), robot_radius_m=0.25)
    assert route is not None
    assert mode in ("direct_astar", "frontier_explore")
    wps = downsample_waypoints(route, spacing_m=0.35)
    assert len(wps) >= 2


def test_frontier_skips_disconnected_outer_frontiers():
    mapper = Global2DOccupancyMapper(map_size_m=20.0, resolution=0.10, origin_x=-10.0, origin_y=-10.0)
    # Create an enclosed free region around (0, 0) with unknown frontier cells on +x inside the box,
    # PLUS an unreachable outer frontier patch closer to goal (5.0, 0.0).
    pts = []
    # Ring wall at radius ~2.0m centered at (0, 0)
    for a in np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False):
        pts.append((2.0 * math.cos(a), 2.0 * math.sin(a), 0.4))
    # Clear only west/south floor inside ring, leaving east side inside ring unknown -> internal frontiers
    for x in np.linspace(-1.4, 0.6, 20):
        for y in np.linspace(-1.4, 1.4, 24):
            if math.hypot(x, y) <= 1.5:
                pts.append((x, y, 0.0))
    arr = np.asarray(pts, dtype=np.float32)
    for _ in range(3):
        mapper.update_scan(arr, robot_x=0.0, robot_y=0.0, robot_z=0.38)
    # Add an isolated observed-free pocket near goal outside the wall
    gix, giy = mapper.world_to_grid(3.8, 0.0)
    mapper.observed[giy - 2 : giy + 3, gix - 2 : gix + 3] = True
    mapper.log_odds[giy - 2 : giy + 3, gix - 2 : gix + 3] = -1.5

    route, mode = plan_global_route(mapper, (0.0, 0.0), (5.0, 0.0), robot_radius_m=0.25)
    assert route is not None
    assert mode == "frontier_explore"
    assert max(p[0] for p in route) < 2.0


def test_mapper_reset_and_ghost_wall_ray_clearing():
    mapper = Global2DOccupancyMapper(map_size_m=20.0, resolution=0.10, origin_x=-10.0, origin_y=-10.0)
    ghost = np.array([[1.5, 0.0, 0.35], [1.5, 0.1, 0.35]], dtype=np.float32)
    for _ in range(4):
        mapper.update_scan(ghost, robot_x=0.0, robot_y=0.0, robot_z=0.38)
    ix, iy = mapper.world_to_grid(1.5, 0.0)
    assert mapper.observed[iy, ix] and mapper.log_odds[iy, ix] > 0.55

    # Clean empty rays seeing floor behind (2.8, 0.0) should wipe drifted ghost within ~1s (10 scans)
    clear_scan = np.array([[2.8, y, 0.0] for y in np.linspace(-0.2, 0.2, 5)], dtype=np.float32)
    for _ in range(12):
        mapper.update_scan(clear_scan, robot_x=0.0, robot_y=0.0, robot_z=0.38)
    assert mapper.log_odds[iy, ix] <= 0.55

    # Explicit reset wipes observed, log_odds, and trap_penalty back to clean state
    mapper.add_trap_zone(1.0, 0.0, radius_m=0.8, penalty=25.0)
    assert float(np.max(mapper.trap_penalty)) > 10.0
    mapper.reset()
    assert not np.any(mapper.observed)
    assert float(np.max(np.abs(mapper.log_odds))) == 0.0
    assert float(np.max(np.abs(mapper.trap_penalty))) == 0.0


def test_trap_zone_forces_detour_around_stool_pocket():
    mapper = Global2DOccupancyMapper(map_size_m=20.0, resolution=0.10, origin_x=-10.0, origin_y=-10.0)
    # Open floor from (0, 0) to (4, 0)
    floor = np.array([[x, y, 0.0] for x in np.linspace(-1.0, 5.0, 25) for y in np.linspace(-3.0, 3.0, 25)], dtype=np.float32)
    mapper.update_scan(floor, robot_x=0.0, robot_y=0.0, robot_z=0.38)
    route_straight, mode = plan_global_route(mapper, (0.0, 0.0), (4.0, 0.0), robot_radius_m=0.28)
    assert route_straight is not None and mode == "direct_astar"
    assert max(abs(p[1]) for p in route_straight) < 0.4

    # Mark center pocket (2.0, 0.0) as a dead-end trap zone -> global A* must detour cleanly around it!
    mapper.add_trap_zone(2.0, 0.0, radius_m=0.9, penalty=28.0)
    route_detour, mode2 = plan_global_route(mapper, (0.0, 0.0), (4.0, 0.0), robot_radius_m=0.28)
    assert route_detour is not None and mode2 == "direct_astar"
    assert max(abs(p[1]) for p in route_detour) > 0.85


def test_near_overhang_chair_not_erased_by_floor_rays():
    mapper = Global2DOccupancyMapper(map_size_m=20.0, resolution=0.10, origin_x=-10.0, origin_y=-10.0)
    # Robot at (0, 0) initially sees an overhanging chair seat at x=0.8..1.2, y=-0.2..0.2, z=0.45
    chair = np.array(
        [[x, y, 0.45] for x in np.linspace(0.8, 1.2, 5) for y in np.linspace(-0.2, 0.2, 5)],
        dtype=np.float32,
    )
    for _ in range(4):
        mapper.update_scan(chair, robot_x=0.0, robot_y=0.0, robot_z=0.38)
    ix, iy = mapper.world_to_grid(1.0, 0.0)
    assert mapper.observed[iy, ix] and mapper.log_odds[iy, ix] > 0.55

    # Robot moves closer to (0.3, 0.0); chair seat enters L1 chin blind cone, while 30 frames of
    # floor rays (z=0.0) pass UNDERNEATH the chair out to 3.5m -> chair MUST NOT be erased!
    floor_under_chair = np.array(
        [[r, y, 0.0] for r in np.linspace(0.6, 3.5, 20) for y in np.linspace(-1.5, 1.5, 25)],
        dtype=np.float32,
    )
    for _ in range(30):
        mapper.update_scan(floor_under_chair, robot_x=0.3, robot_y=0.0, robot_z=0.38)
    assert mapper.log_odds[iy, ix] > 0.55, f"Overhanging chair was erased by floor rays: log_odds={mapper.log_odds[iy, ix]:.2f}"

    route, mode = plan_global_route(mapper, (0.3, 0.0), (3.0, 0.0), robot_radius_m=0.28)
    assert route is not None and mode == "direct_astar"
    # Route must detour laterally past the chair rather than walking through (1.0, 0.0)
    min_dist_to_chair = min(math.hypot(px - 1.0, py - 0.0) for px, py in route)
    assert min_dist_to_chair > 0.35, f"Route walked too close to chair: {min_dist_to_chair:.2f}m"


def test_contact_stall_hard_obstacle_forces_detour():
    mapper = Global2DOccupancyMapper(map_size_m=20.0, resolution=0.10, origin_x=-10.0, origin_y=-10.0)
    floor = np.array(
        [[x, y, 0.0] for x in np.linspace(-1.0, 4.0, 20) for y in np.linspace(-2.0, 2.0, 20)],
        dtype=np.float32,
    )
    mapper.update_scan(floor, robot_x=0.0, robot_y=0.0, robot_z=0.38)
    # Stamp virtual hard obstacle where Go2 bumped into an unseen overhang
    mapper.add_hard_obstacle(0.8, 0.0, radius_m=0.26)
    mapper.add_trap_zone(0.8, 0.0, radius_m=0.80, penalty=36.0)
    ix, iy = mapper.world_to_grid(0.8, 0.0)
    assert mapper.observed[iy, ix] and mapper.log_odds[iy, ix] > 1.5
    route, mode = plan_global_route(mapper, (0.0, 0.0), (3.0, 0.0), robot_radius_m=0.28)
    assert route is not None and mode == "direct_astar"
    min_dist = min(math.hypot(px - 0.8, py - 0.0) for px, py in route)
    assert min_dist > 0.45, f"Route did not clear stamped contact obstacle: {min_dist:.2f}m"
