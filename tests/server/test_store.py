import numpy as np
import pytest

from api.store import MapGenerationError, MapNotFound, MapStore


def test_loads_saved_maps(maps_dir):
    store = MapStore(maps_dir)
    ids = [m.id for m in store.list()]
    assert ids == ["empty", "sealed", "wall"]
    assert store.get("wall").obstacle_count == 10 * 5 - 4


def test_skips_non_3d_files(maps_dir):
    np.save(maps_dir / "flat.npy", np.zeros((4, 4)))
    store = MapStore(maps_dir)
    with pytest.raises(MapNotFound):
        store.get("flat")


def test_missing_maps_dir_is_not_fatal(tmp_path):
    assert MapStore(tmp_path / "nope").list() == []


def test_generate_is_idempotent(maps_dir):
    store = MapStore(maps_dir)
    a, created_a = store.generate("random", (20, 20, 8), seed=1, density=0.1)
    b, created_b = store.generate("random", (20, 20, 8), seed=1, density=0.1)
    assert a is b
    assert created_a and not created_b
    assert a.id == "random_20x20x8_seed1_d10"


def test_density_ignored_for_non_random_maps(maps_dir):
    rec, _ = MapStore(maps_dir).generate("canyon", (20, 20, 8), seed=1, density=0.3)
    assert rec.density is None
    assert rec.id == "canyon_20x20x8_seed1"


def test_oldest_generated_map_is_evicted(maps_dir):
    store = MapStore(maps_dir, max_generated=2)
    first, _ = store.generate("maze", (13, 13, 7), seed=1)
    store.generate("maze", (13, 13, 7), seed=2)
    store.generate("maze", (13, 13, 7), seed=3)
    with pytest.raises(MapNotFound):
        store.get(first.id)
    assert store.get("empty")   # saved maps are never evicted


def test_recently_used_map_is_kept(maps_dir):
    store = MapStore(maps_dir, max_generated=2)
    first, _ = store.generate("maze", (13, 13, 7), seed=1)
    store.generate("maze", (13, 13, 7), seed=2)
    store.get(first.id)                              # touch it
    store.generate("maze", (13, 13, 7), seed=3)      # evicts seed 2 instead
    assert store.get(first.id)


def test_unknown_map_type(maps_dir):
    with pytest.raises(MapGenerationError):
        MapStore(maps_dir).generate("volcano", (20, 20, 8), seed=1)


def test_unconnectable_map_raises_generation_error(maps_dir):
    with pytest.raises(MapGenerationError):
        MapStore(maps_dir).generate("random", (20, 20, 8), seed=1, density=0.95)
