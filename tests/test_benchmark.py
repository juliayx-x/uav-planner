import scripts.run_benchmark as rb


def test_conditions_include_both_planners():
    algos = {c["algo"] for c in rb.CONDITIONS}
    assert algos == {"astar", "rrt_star"}


def test_maze_start_and_goal_are_free():
    for seed in range(3):
        grid = rb.generate_map("maze", "low", 0, seed=seed)
        start, goal = rb._pick_start_goal(grid, env_class="maze", seed=seed)
        assert grid.is_free(*start)
        assert grid.is_free(*goal)


def test_density_conditions_only_for_random_maps():
    for c in rb.CONDITIONS:
        if c["env"] == "random":
            assert c["density"] in ("low", "medium", "high")
        else:
            assert c["density"] == "default"
    # and those conditions can actually build a map
    rb.generate_map("canyon", "default", 0, seed=0)


def test_planning_is_timed_without_tracemalloc(monkeypatch):
    import tracemalloc
    from uav_planner.voxel_grid import VoxelGrid

    tracing = []
    real = rb.AStarPlanner

    class Spy(real):
        def search(self):
            tracing.append(tracemalloc.is_tracing())
            return super().search()

    monkeypatch.setattr(rb, "AStarPlanner", Spy)
    row = rb.run_single_trial("astar", VoxelGrid(10, 10, 10), (0, 0, 0), (9, 9, 9),
                              "random", "low", 0, 0, seed=0)
    assert tracing[0] is False          # the timed run
    assert row["memory_kb"] > 0


def test_existing_results_file_is_not_appended_to_by_default(tmp_path, monkeypatch):
    import pytest
    results = tmp_path / "results.csv"
    results.write_text("old\n")
    monkeypatch.setattr(rb, "RESULTS_PATH", results)

    with pytest.raises(SystemExit):
        rb.run_all_conditions(conditions=[])
    assert results.read_text() == "old\n"

    rb.run_all_conditions(conditions=[], overwrite=True)
    assert not results.exists()
