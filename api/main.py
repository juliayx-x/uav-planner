from fastapi import FastAPI

app = FastAPI(
    title="UAV Planner API",
    description="Plan 3D UAV paths with A* and RRT* on voxel maps.",
    version="0.1.0",
)


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok"}
