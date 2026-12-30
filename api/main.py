import logging
import os

from fastapi import FastAPI

from api.config import Settings
from api.middleware import RequestLogMiddleware
from api.routes import maps, plan
from api.store import MapStore


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Tests pass their own Settings; the server reads the environment."""
    settings = settings or Settings.from_env()

    app = FastAPI(
        title="UAV Planner API",
        description="Plan 3D UAV paths with A* and RRT* on voxel maps.",
        version="0.1.0",
    )
    app.state.settings = settings
    app.state.store = MapStore(settings.maps_dir, settings.max_generated_maps)

    @app.get("/health", tags=["meta"])
    def health():
        return {"status": "ok"}

    app.add_middleware(RequestLogMiddleware)
    app.include_router(maps.router)
    app.include_router(plan.router)
    return app


# uvicorn only sets up its own loggers; this makes the API's logs visible too
logging.basicConfig(
    level=os.environ.get("UAV_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = create_app()
