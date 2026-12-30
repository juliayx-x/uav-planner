from pathlib import Path

from api.config import Settings
from uav_planner.paths import MAPS_DIR


def test_defaults_without_env(monkeypatch):
    for var in ("UAV_MAPS_DIR", "UAV_MAX_GENERATED_MAPS", "UAV_MAX_RRT_ITERS", "UAV_MAX_MAP_DIM"):
        monkeypatch.delenv(var, raising=False)
    assert Settings.from_env() == Settings()
    assert Settings().maps_dir == MAPS_DIR


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("UAV_MAPS_DIR", "/srv/maps")
    monkeypatch.setenv("UAV_MAX_GENERATED_MAPS", "7")
    monkeypatch.setenv("UAV_MAX_RRT_ITERS", "100")
    monkeypatch.setenv("UAV_MAX_MAP_DIM", "40")
    s = Settings.from_env()
    assert s == Settings(maps_dir=Path("/srv/maps"), max_generated_maps=7,
                         max_rrt_iters=100, max_map_dim=40)
