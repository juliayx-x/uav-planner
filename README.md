# UAV 3D Path Planner

Compares A* and RRT* path planning on 3D voxel maps (random, canyon, clustered and maze environments).

## Project layout

```
uav_planner/            importable code (no side effects on import)
  voxel_grid.py         VoxelGrid: occupancy grid + visualisation
  metrics.py            path length, smoothness, altitude utilisation
  paths.py              standard data/results locations
  maps/                 map generators (random, canyon, clustered, maze) + BFS connectivity check
  planners/             AStarPlanner, RRTStarPlanner
scripts/                entry points you run
  generate_maps.py      generate the seed-42 maps -> data/maps/
  plot_maps.py          plot all saved maps -> results/figures/
  compare_planners.py   A* vs RRT* side-by-side figures -> results/figures/
  run_benchmark.py      batch trials -> results/results.csv
  sim_pybullet.py       fly planned paths with a simulated quadrotor (PyBullet)
api/                    REST API (FastAPI) around the planners
  main.py               app setup
  routes/               /maps and /plan endpoints
  store.py              saved + generated maps, kept in memory
  planning.py           runs a planner for a request
tests/                  pytest unit tests (tests/server/ for the API)
data/maps/              saved .npy maps (inputs)
results/                generated CSVs and figures (outputs)
scratch/                learning / throwaway experiments
```

## Setup

```
pip install -r requirements.txt
```

## How to run

Run everything from the repo root:

```
python -m scripts.generate_maps
python -m scripts.plot_maps
python -m scripts.compare_planners
python -m scripts.run_benchmark
pytest
```

## PyBullet simulation

`scripts/sim_pybullet.py` flies the planned paths with a simulated quadrotor in
[PyBullet](https://pybullet.org). It plans a path, turns it into a smooth trajectory, and
a controller flies a 1 kg quadrotor along it, reporting tracking error, collisions and
whether it reached the goal.

<table>
  <tr>
    <td><img src="results/figures/sim_clustered_rrt_star.png" alt="RRT* path flown through the clustered map"></td>
    <td><img src="results/figures/sim_canyon_astar.png" alt="A* path flown through gaps in the canyon walls"></td>
  </tr>
  <tr>
    <td align="center">RRT* through the clustered map</td>
    <td align="center">A* through the gaps in the canyon walls</td>
  </tr>
</table>

<img src="results/figures/sim_chase_view.png" alt="Chase-camera view of the drone mid-flight">

*Chase view mid-flight. Orange is the planned path, blue is where the drone actually flew;
the green and red spheres mark the start and goal.*

Run it (PyBullet needs Python 3.10–3.12; it has no prebuilt wheel for 3.13):

```
pip install pybullet
python -m scripts.sim_pybullet                                   # all planners, prints a results table
python -m scripts.sim_pybullet --gui --map clustered_seed42 --planner rrt_star
python -m scripts.sim_pybullet --gui --map canyon_seed42 --start 1 1 0 --goal 48 48 0 --planner astar
```

In the GUI window, scroll to zoom and ctrl+drag to rotate. The drone is a simple rigid
body with thrust and torque applied directly (no motor model or drag).

## REST API

The planners are also available as a REST API built with FastAPI.

### Run it

With Docker:

```
docker compose up --build
```

Or directly:

```
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Then open http://localhost:8000/docs for interactive docs where you can try every endpoint.

### Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/maps` | List saved maps (from `data/maps/`) and generated ones |
| GET | `/maps/{id}` | One map's size and obstacle count |
| GET | `/maps/{id}/obstacles` | Coordinates of every occupied voxel |
| POST | `/maps` | Generate a map (`random`, `canyon`, `clustered`, `maze`) |
| POST | `/plan` | Plan a path with A* or RRT* |

### Examples

Plan with A* on a saved map:

```
curl -X POST localhost:8000/plan -H 'content-type: application/json' \
  -d '{"map_id": "clustered_seed42", "start": [3, 3, 2], "goal": [47, 47, 18]}'
```

```json
{
  "map_id": "clustered_seed42",
  "algorithm": "astar",
  "success": true,
  "path": [[3, 3, 2], [4, 4, 2], "..."],
  "metrics": {"time_ms": 88.4, "nodes_explored": 801, "waypoints": 46,
              "path_length": 67.9, "smoothness": 4, "altitude_utilisation": 0.196}
}
```

Generate a map, then plan on it with RRT*:

```
curl -X POST localhost:8000/maps -H 'content-type: application/json' \
  -d '{"env": "clustered", "seed": 3}'

curl -X POST localhost:8000/plan -H 'content-type: application/json' \
  -d '{"map_id": "clustered_50x50x20_seed3", "start": [0, 0, 0], "goal": [49, 49, 19],
       "algorithm": "rrt_star", "rrt_star": {"max_iters": 3000, "seed": 7}}'
```

RRT* is much slower than A* (a few seconds for 3000 iterations on a 50 x 50 x 20 map).

### Behaviour

- Generating the same map twice returns the same id (`201` the first time, `200` after).
- A start or goal outside the map or inside an obstacle is rejected with `422` and a reason.
- If no path exists, `/plan` still returns `200` with `"success": false`.
- RRT* results are repeatable: the same `seed` gives the same path.
- Every response has an `X-Request-ID` header (yours is echoed back if you send one) and an `X-Process-Time-Ms` header, and each request is logged.
- Generated maps live in memory, so they are lost on restart; the oldest are dropped past `UAV_MAX_GENERATED_MAPS`.

### Settings

Set with environment variables (see `docker-compose.yml`):

| Variable | Default | Meaning |
|---|---|---|
| `UAV_MAPS_DIR` | `data/maps` | Folder of saved `.npy` maps |
| `UAV_MAX_GENERATED_MAPS` | `50` | Generated maps kept in memory |
| `UAV_MAX_RRT_ITERS` | `20000` | Largest `rrt_star.max_iters` accepted |
| `UAV_MAX_MAP_DIM` | `100` | Largest map dimension for `POST /maps` |
| `UAV_LOG_LEVEL` | `INFO` | Log level |
