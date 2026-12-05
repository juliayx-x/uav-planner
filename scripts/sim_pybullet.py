"""
Fly planner paths with a simulated quadrotor in PyBullet.

Pipeline:  voxel map -> plan (A* / RRT*) -> optional line-of-sight shortcut
           -> time-parametrised reference trajectory -> geometric (SE(3))
           controller -> PyBullet rigid-body physics -> flight metrics.

Drop this file into scripts/ and run from the repo root:

    python -m scripts.sim_pybullet                     # headless, prints a table
    python -m scripts.sim_pybullet --gui --planner astar_short
    python -m scripts.sim_pybullet --map random_seed42 --traj linear

Needs:  pip install pybullet   (use Python 3.10-3.12; 3.13 has no wheel yet)
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
from uav_planner.paths import MAPS_DIR
from uav_planner.voxel_grid import VoxelGrid
from uav_planner.planners.astar import AStarPlanner
from uav_planner.planners.rrt_star import RRTStarPlanner, is_segment_free

# --------------------------------------------------------------------------
# World / vehicle parameters
# --------------------------------------------------------------------------
VOXEL = 0.5            # metres per voxel -> 50x50x20 map = 25 x 25 x 10 m
DT = 1 / 240           # physics step (PyBullet default)
G = 9.81
MASS = 1.0             # kg
BODY = (0.30, 0.30, 0.08)   # drone collision box (m)
MAX_THRUST = 2.5 * MASS * G  # thrust-to-weight 2.5
CRUISE = 1.5           # m/s reference speed along the path
ACCEL = 1.0            # m/s^2 accel/decel at start and end of the path

KP, KV = 6.0, 4.5      # position / velocity gains (per kg)
KR, KW = 1.0, 0.12     # attitude / body-rate gains


def to_world(voxel):
    return (np.asarray(voxel, dtype=float) + 0.5) * VOXEL


# --------------------------------------------------------------------------
# Path post-processing
# --------------------------------------------------------------------------
def shortcut(grid, path):
    """Greedy line-of-sight pruning: keep a waypoint only when the next one
    can't be seen from the last kept one. Turns a jagged 26-connected A*
    path into an any-angle path (what Theta* would give you more cleanly)."""
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not is_segment_free(grid, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def trapezoid(length, vmax=CRUISE, amax=ACCEL):
    """Distance-along-path profile s(t) with accel/cruise/decel phases.
    Returns (f(t) -> (s, s_dot, s_ddot), duration)."""
    ta = vmax / amax
    if amax * ta * ta > length:              # too short to reach cruise speed
        ta = math.sqrt(length / amax); vmax = amax * ta
    tc = (length - amax * ta * ta) / vmax
    T = 2 * ta + tc

    def f(t):
        if t <= 0:
            return 0.0, 0.0, 0.0
        if t < ta:
            return 0.5 * amax * t * t, amax * t, amax
        if t < ta + tc:
            return 0.5 * amax * ta * ta + vmax * (t - ta), vmax, 0.0
        if t < T:
            r = T - t
            return length - 0.5 * amax * r * r, amax * r, -amax
        return length, 0.0, 0.0
    return f, T


def make_reference(waypoints_w, mode="spline"):
    """Return f(t) -> (pos, vel, acc) and total duration T.
    Geometry is parametrised by cumulative chord length u; timing comes from a
    trapezoidal speed profile u(t), so both modes start and stop at rest.
    'linear' = straight segments (velocity direction jumps at corners),
    'spline' = C2 cubic spline through the waypoints (may cut corners!)."""
    W = np.asarray(waypoints_w)
    seg = np.linalg.norm(np.diff(W, axis=0), axis=1)
    W = W[np.concatenate([[True], seg > 1e-9])]
    u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))])
    prof, T = trapezoid(u[-1])

    if mode == "spline" and len(W) >= 3:
        cs = CubicSpline(u, W, bc_type="natural")
        d1, d2 = cs.derivative(1), cs.derivative(2)

        def geom(s):
            return cs(s), d1(s), d2(s)
    else:
        def geom(s):
            k = min(np.searchsorted(u, s, side="right") - 1, len(W) - 2)
            d = W[k + 1] - W[k]
            L = np.linalg.norm(d)
            return W[k] + d * (s - u[k]) / L, d / L, np.zeros(3)

    def ref(t):
        s, sd, sdd = prof(t)
        P, dP, ddP = geom(s)
        return P, dP * sd, ddP * sd * sd + dP * sdd   # chain rule
    return ref, T


# --------------------------------------------------------------------------
# PyBullet scene
# --------------------------------------------------------------------------
def build_world(grid_arr, gui):
    cid = p.connect(p.GUI if gui else p.DIRECT)
    p.setGravity(0, 0, -G)
    p.setTimeStep(DT)

    half = [VOXEL / 2] * 3
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                              rgbaColor=[0.55, 0.55, 0.6, 0.35]) if gui else -1
    occ = np.argwhere(grid_arr == 1)
    obstacle_ids = set()
    # batchPositions creates many static bodies in one call (fast)
    for chunk in np.array_split(occ, max(1, len(occ) // 2000)):
        if len(chunk) == 0:
            continue
        ids = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                                baseVisualShapeIndex=vis,
                                batchPositions=[to_world(c).tolist() for c in chunk])
        obstacle_ids.update(ids if isinstance(ids, (list, tuple)) else [ids])

    # floor (z=0 of the voxel map)
    plane = p.createCollisionShape(p.GEOM_PLANE)
    obstacle_ids.add(p.createMultiBody(0, plane))
    return cid, obstacle_ids


def make_drone(pos):
    half = [b / 2 for b in BODY]
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.1, 0.4, 0.9, 1])
    drone = p.createMultiBody(MASS, col, vis, basePosition=pos.tolist())
    p.changeDynamics(drone, -1, linearDamping=0, angularDamping=0)
    J = np.array(p.getDynamicsInfo(drone, -1)[2])  # local inertia diagonal
    return drone, J


# --------------------------------------------------------------------------
# Geometric controller (Lee, Leok & McClamroch 2010), simplified
# --------------------------------------------------------------------------
def vee(M):
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


def controller(state, ref, J, yaw_d=0.0):
    pos, vel, R, w_body = state
    p_d, v_d, a_d = ref
    F = MASS * (-KP * (pos - p_d) - KV * (vel - v_d) + a_d + np.array([0, 0, G]))

    b3 = R[:, 2]
    thrust = float(np.clip(F @ b3, 0.0, MAX_THRUST))

    b3d = F / (np.linalg.norm(F) + 1e-9)
    b1c = np.array([math.cos(yaw_d), math.sin(yaw_d), 0.0])
    b2d = np.cross(b3d, b1c); b2d /= np.linalg.norm(b2d)
    Rd = np.column_stack([np.cross(b2d, b3d), b2d, b3d])

    eR = 0.5 * vee(Rd.T @ R - R.T @ Rd)
    tau_body = -KR * eR - KW * w_body + np.cross(w_body, J * w_body)
    return thrust, tau_body


def read_state(drone):
    pos, quat = p.getBasePositionAndOrientation(drone)
    vel, w_world = p.getBaseVelocity(drone)
    R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
    return np.array(pos), np.array(vel), R, R.T @ np.array(w_world)


# --------------------------------------------------------------------------
# One flight
# --------------------------------------------------------------------------
def fly(grid_arr, waypoints_vox, traj="spline", gui=False, realtime=False):
    vg = VoxelGrid(*grid_arr.shape); vg.grid = grid_arr
    W = [to_world(w) for w in waypoints_vox]
    ref, T = make_reference(W, mode=traj)

    # how many reference samples sit inside an occupied voxel? (spline corner cutting)
    ts = np.arange(0, T, 0.02)
    inside = sum(not vg.is_free(*np.floor(ref(t)[0] / VOXEL).astype(int)) for t in ts)

    cid, obstacles = build_world(grid_arr, gui)
    drone, J = make_drone(W[0])
    if gui:
        for a, b in zip(W, W[1:]):
            p.addUserDebugLine(a, b, [1, 0.5, 0], 2)

    errs, thrust_int, collisions, t = [], 0.0, 0, 0.0
    first_hit, crashed = None, False
    t_end = T + 3.0  # allow settling at the goal
    while t < t_end:
        state = read_state(drone)
        r = ref(t)
        thrust, tau_b = controller(state, r, J)
        pos, _, R, _ = state
        p.applyExternalForce(drone, -1, (R[:, 2] * thrust).tolist(), pos.tolist(), p.WORLD_FRAME)
        p.applyExternalTorque(drone, -1, (R @ tau_b).tolist(), p.WORLD_FRAME)
        p.stepSimulation()

        errs.append(np.linalg.norm(pos - r[0]))
        thrust_int += thrust * DT
        if any(c[2] in obstacles for c in p.getContactPoints(bodyA=drone)):
            collisions += 1
            if first_hit is None:
                first_hit = t
        t += DT
        if errs[-1] > 1.0 or R[2, 2] < 0.5:   # >1 m off track or >60 deg tilt
            crashed = True
            break
        if realtime:
            time.sleep(DT)

    final_err = np.linalg.norm(read_state(drone)[0] - W[-1])
    p.disconnect(cid)
    errs = np.array(errs)
    return {
        "crashed": crashed,
        "first_contact_s": first_hit,
        "waypoints": len(waypoints_vox),
        "ref_time_s": T,
        "rms_err_m": float(np.sqrt(np.mean(errs ** 2))),
        "max_err_m": float(errs.max()),
        "final_err_m": float(final_err),
        "collision_steps": collisions,
        "ref_in_obstacle": inside,
        "impulse_Ns": thrust_int,   # crude energy proxy
    }


def plan(grid_arr, start, goal, which, seed=0):
    vg = VoxelGrid(*grid_arr.shape); vg.grid = grid_arr
    if which.startswith("astar"):
        path = AStarPlanner(vg, start, goal).search()
        if path and which == "astar_short":
            path = shortcut(vg, path)
    elif which == "rrt_star":
        path = RRTStarPlanner(vg, start, goal, rng=np.random.default_rng(seed)).search(max_iters=3000)
        if path and tuple(path[-1]) != tuple(goal) and is_segment_free(vg, path[-1], goal):
            path = path + [tuple(goal)]   # RRT* stops within 3 voxels; finish the job
    else:
        raise ValueError(which)
    return path


def main():
    global VOXEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="clustered_seed42")
    ap.add_argument("--start", type=int, nargs=3, default=(3, 3, 2))
    ap.add_argument("--goal", type=int, nargs=3, default=(47, 47, 18))
    ap.add_argument("--planner", choices=["astar", "astar_short", "rrt_star", "all"], default="all")
    ap.add_argument("--traj", choices=["linear", "spline"], default="spline")
    ap.add_argument("--voxel", type=float, default=VOXEL, help="metres per voxel")
    ap.add_argument("--gui", action="store_true")
    args = ap.parse_args()

    grid_arr = np.load(MAPS_DIR / f"{args.map}.npy").astype(np.uint8)
    start, goal = tuple(args.start), tuple(args.goal)
    planners = ["astar", "astar_short", "rrt_star"] if args.planner == "all" else [args.planner]

    VOXEL = args.voxel
    hdr = f"{'planner':<12}{'result':>8}{'1stHit':>7}{'wps':>5}{'T(s)':>7}{'rms(m)':>8}{'max(m)':>8}{'final(m)':>9}{'collide':>8}{'refInObs':>9}{'impulse':>9}"
    print(f"map={args.map} traj={args.traj}\n{hdr}")
    for name in planners:
        path = plan(grid_arr, start, goal, name)
        if path is None:
            print(f"{name:<12}  no path"); continue
        m = fly(grid_arr, path, traj=args.traj, gui=args.gui, realtime=args.gui)
        hit = "-" if m["first_contact_s"] is None else f"{m['first_contact_s']:.1f}"
        print(f"{name:<12}{'CRASH' if m['crashed'] else 'ok':>8}{hit:>7}{m['waypoints']:>5}{m['ref_time_s']:>7.1f}{m['rms_err_m']:>8.3f}"
              f"{m['max_err_m']:>8.3f}{m['final_err_m']:>9.3f}{m['collision_steps']:>8}"
              f"{m['ref_in_obstacle']:>9}{m['impulse_Ns']:>9.1f}")


if __name__ == "__main__":
    main()
