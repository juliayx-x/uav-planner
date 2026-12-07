import scripts.run_benchmark as rb


def test_conditions_include_both_planners():
    algos = {c["algo"] for c in rb.CONDITIONS}
    assert algos == {"astar", "rrt_star"}
