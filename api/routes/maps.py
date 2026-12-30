from fastapi import APIRouter, Depends, HTTPException, Request

from api.schemas import MapSummary
from api.store import MapNotFound, MapRecord, MapStore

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
