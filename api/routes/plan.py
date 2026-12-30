from fastapi import APIRouter, Depends, HTTPException, Request

from api.planning import InvalidPlanRequest, run_plan
from api.routes.maps import get_map_or_404, get_store
from api.schemas import PlanRequest, PlanResponse
from api.store import MapStore

router = APIRouter(tags=["planning"])


# A plain `def` (not `async def`): planning is CPU-bound, so FastAPI runs it
# in its thread pool instead of blocking the event loop for other requests.
@router.post("/plan", response_model=PlanResponse)
def plan(req: PlanRequest, request: Request, store: MapStore = Depends(get_store)):
    """Plan a path on a map. success is false (still 200) when no path exists."""
    record = get_map_or_404(store, req.map_id)
    try:
        return run_plan(record.grid, req, request.app.state.settings.max_rrt_iters)
    except InvalidPlanRequest as e:
        raise HTTPException(status_code=422, detail=str(e))
