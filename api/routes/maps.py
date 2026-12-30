import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request, Response

from api.schemas import MapCreate, MapObstacles, MapSummary
from api.store import MapGenerationError, MapNotFound, MapRecord, MapStore

router = APIRouter(prefix="/maps", tags=["maps"])


def get_store(request: Request) -> MapStore:
    return request.app.state.store


def summarise(record: MapRecord) -> MapSummary:
    return MapSummary(
        id=record.id,
        source=record.source,
        shape=record.grid.shape,
        obstacle_count=record.obstacle_count,
        obstacle_fraction=round(record.obstacle_fraction, 4),
        env=record.env,
        seed=record.seed,
        density=record.density,
    )


def get_map_or_404(store: MapStore, map_id: str) -> MapRecord:
    try:
        return store.get(map_id)
    except MapNotFound:
        raise HTTPException(status_code=404, detail=f"map '{map_id}' not found")


@router.get("", response_model=list[MapSummary])
def list_maps(store: MapStore = Depends(get_store)):
    """All saved and generated maps."""
    return [summarise(m) for m in store.list()]


@router.get("/{map_id}", response_model=MapSummary)
def get_map(map_id: str, store: MapStore = Depends(get_store)):
    return summarise(get_map_or_404(store, map_id))


@router.get("/{map_id}/obstacles", response_model=MapObstacles)
def get_obstacles(map_id: str, store: MapStore = Depends(get_store)):
    """Coordinates of every occupied voxel, e.g. for drawing the map in a client."""
    record = get_map_or_404(store, map_id)
    coords = np.argwhere(record.grid.grid == 1).tolist()
    return MapObstacles(id=record.id, shape=record.grid.shape, obstacles=coords)


@router.post("", response_model=MapSummary, status_code=201,
             responses={200: {"description": "This map had already been generated"}})
def create_map(body: MapCreate, request: Request, response: Response,
               store: MapStore = Depends(get_store)):
    """Generate a map. The same env, shape, seed and density always give the same map and id."""
    max_dim = request.app.state.settings.max_map_dim
    if max(body.shape) > max_dim:
        raise HTTPException(status_code=422, detail=f"each map dimension must be at most {max_dim}")
    if body.density is not None and body.env != "random":
        raise HTTPException(status_code=422, detail="density only applies to random maps")

    try:
        record, created = store.generate(body.env, body.shape, body.seed, body.density)
    except MapGenerationError as e:
        raise HTTPException(status_code=422, detail=str(e))

    if not created:
        response.status_code = 200
    return summarise(record)
