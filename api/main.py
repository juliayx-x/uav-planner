from fastapi import FastAPI

from api.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Tests pass their own Settings; the server reads the environment."""
    settings = settings or Settings.from_env()

    app = FastAPI(
        title="UAV Planner API",
        description="Plan 3D UAV paths with A* and RRT* on voxel maps.",
        version="0.1.0",
    )
    app.state.settings = settings

    @app.get("/health", tags=["meta"])
    def health():
        return {"status": "ok"}

    return app


app = create_app()
