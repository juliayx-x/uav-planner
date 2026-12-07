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
