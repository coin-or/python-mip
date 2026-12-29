from pathlib import Path

import pytest

from mip import BINARY, CBC, MAXIMIZE, Model, OptimizationStatus, xsum


def spp_model(sense=None):
    kwargs = {"solver_name": CBC}
    if sense:
        kwargs["sense"] = sense
    model = Model(**kwargs)
    model.verbose = 0
    variables = [model.add_var(var_type=BINARY) for _ in range(4)]
    costs = (5, 1, 3, 0) if sense == MAXIMIZE else (-5, 1, 3, 0)
    model.objective = xsum(c * x for c, x in zip(costs, variables)) + 7
    model += variables[0] + variables[1] + variables[3] == 1
    model += variables[1] + variables[2] + variables[3] == 1
    model.cbc_set_parameter("sppGraspIterations", 10)
    model.cbc_set_parameter("sppGraspWork", 1)
    model.cbc_set_parameter("randomCbcSeed", 42)
    return model, variables


@pytest.mark.parametrize("strengthen", [False, True])
@pytest.mark.parametrize("sense", [None, MAXIMIZE])
def test_spp_grasp_without_lp_and_later_solve(strengthen, sense):
    model, variables = spp_model(sense)
    events = []
    model.cbc_progress_callback = events.append
    if strengthen:
        assert model.cbc_strengthen() == OptimizationStatus.LOADED
    assert model.cbc_run_spp_grasp() == OptimizationStatus.FEASIBLE
    assert model.objective_bound is None
    assert model.objective_value == pytest.approx(15 if sense == MAXIMIZE else 5)
    assert variables[0].x + variables[1].x + variables[3].x == pytest.approx(1)
    assert variables[1].x + variables[2].x + variables[3].x == pytest.approx(1)
    assert any(e.kind == "incumbent" and e.source == "SppGrasp" for e in events)
    assert events[-1].primal == pytest.approx(model.objective_value)
    assert all(e.dual is None for e in events)
    assert model.optimize() == OptimizationStatus.OPTIMAL
    assert model.objective_value == pytest.approx(15 if sense == MAXIMIZE else 5)


def test_strengthening_reindexes_and_invalidates_constraints():
    model = Model(solver_name=CBC)
    model.verbose = 0
    x = [model.add_var(var_type=BINARY) for _ in range(3)]
    first = model.add_constr(x[0] + x[1] == 1, "first")
    deleted = model.add_constr(2 * x[0] + 2 * x[1] == 2, "duplicate")
    last = model.add_constr(x[1] + x[2] <= 1, "last")
    assert model.cbc_strengthen() == OptimizationStatus.LOADED
    assert model.num_rows == len(model.constrs) == 2
    assert model.constrs[0] is first
    assert model.constrs[1] is last
    assert deleted.idx == -1
    assert last.idx == 1 and model.constr_by_name("last").idx == 1
    assert [v.idx for v in x] == [0, 1, 2]
    assert model.optimize() == OptimizationStatus.OPTIMAL


def test_strengthening_detects_infeasibility_and_clears_solution():
    model = Model(solver_name=CBC)
    model.verbose = 0
    x = model.add_var(var_type=BINARY)
    assert model.optimize() == OptimizationStatus.OPTIMAL
    model += x >= 1
    model += x <= 0
    assert model.cbc_strengthen() == OptimizationStatus.INFEASIBLE
    assert x.x is None
    assert model.objective_value is None


def test_progress_log_and_callback_lifetime():
    model, _ = spp_model()
    events = []
    model.cbc_progress_callback = events.append
    model.store_search_progress_log = True
    assert model.optimize() == OptimizationStatus.OPTIMAL
    assert events[-1].kind == "final"
    assert events[-1].primal == pytest.approx(model.objective_value)
    assert events[-1].dual == pytest.approx(model.objective_bound)
    assert model.search_progress_log.log[-1][1] == pytest.approx((5, 5))
    count = len(events)
    model.cbc_progress_callback = None
    model.store_search_progress_log = False
    assert model.optimize() == OptimizationStatus.OPTIMAL
    assert len(events) == count
    model.store_search_progress_log = True
    assert model.optimize() == OptimizationStatus.OPTIMAL
    assert model.search_progress_log.log[-1][1] == pytest.approx((5, 5))


def test_maximize_final_progress_uses_original_objective_sense():
    model, _ = spp_model(MAXIMIZE)
    events = []
    model.cbc_progress_callback = events.append
    model.store_search_progress_log = True
    assert model.optimize() == OptimizationStatus.OPTIMAL
    assert events[-1].kind == "final"
    assert events[-1].primal == events[-1].dual == pytest.approx(15)
    assert model.search_progress_log.log[-1][1] == pytest.approx((15, 15))


def test_stopped_before_root_lp_has_no_dual_bound():
    model, _ = spp_model()
    assert model.cbc_run_spp_grasp() == OptimizationStatus.FEASIBLE
    incumbent = model.objective_value
    events = []
    model.cbc_progress_callback = events.append
    assert model.optimize(max_seconds=0) == OptimizationStatus.FEASIBLE
    assert model.objective_value == incumbent
    assert model.objective_bound is None
    assert model.gap == float("inf")
    assert events[-1].primal == incumbent
    assert events[-1].dual is None


def test_callback_can_stop_a_search():
    model = Model(solver_name=CBC)
    model.verbose = 0
    model.read(str(Path(__file__).parent / "data" / "10teams.mps.gz"))
    events = []

    def stop(event):
        events.append(event)
        return event.kind != "final"

    model.cbc_progress_callback = stop
    assert model.optimize(max_seconds=5) in (
        OptimizationStatus.FEASIBLE,
        OptimizationStatus.NO_SOLUTION_FOUND,
    )
    assert events[0].kind != "final"
    assert events[-1].kind == "final"


def test_spp_artificial_slack_parameter():
    for artificial, expected in (
        (0, OptimizationStatus.NO_SOLUTION_FOUND),
        (1.1, OptimizationStatus.FEASIBLE),
    ):
        model = Model(solver_name=CBC)
        model.verbose = 0
        x = [model.add_var(var_type=BINARY) for _ in range(2)]
        model.objective = x[0] + 2 * x[1]
        model += x[0] + x[1] == 1
        model += x[0] + x[1] == 1
        model.cbc_set_parameter("sppGraspArtificial", artificial)
        model.cbc_set_parameter("sppGraspWork", 1)
        model.cbc_set_parameter("sppGraspIterations", 10)
        assert model.cbc_run_spp_grasp() == expected


def test_callback_exception_is_propagated_and_model_can_be_reused():
    model, variables = spp_model()

    def fail(event):
        raise ValueError("callback failed")

    model.cbc_progress_callback = fail
    with pytest.raises(ValueError, match="callback failed"):
        model.cbc_run_spp_grasp()
    assert model.status == OptimizationStatus.LOADED
    assert variables[0].x is None
    model.cbc_progress_callback = None
    assert model.optimize() == OptimizationStatus.OPTIMAL


def test_solve_callback_exception_clears_previous_result():
    model, variables = spp_model()
    assert model.optimize() == OptimizationStatus.OPTIMAL

    def fail(event):
        raise RuntimeError("progress failed")

    model.cbc_progress_callback = fail
    with pytest.raises(RuntimeError, match="progress failed"):
        model.optimize()
    assert model.status == OptimizationStatus.LOADED
    assert variables[0].x is None
    assert model.objective_value is None


def test_reject_invalid_callback_and_lazy_constraints():
    model, _ = spp_model()
    with pytest.raises(TypeError):
        model.cbc_progress_callback = 1
    with pytest.raises(ValueError):
        model.cbc_set_parameter("solve", "")
    model.lazy_constrs_generator = object()
    with pytest.raises(ValueError, match="lazy"):
        model.cbc_run_spp_grasp()


def test_spp_rejects_sos():
    model, variables = spp_model()
    model.add_sos([(variables[0], 1), (variables[1], 2)], 1)
    with pytest.raises(RuntimeError, match="unsupported"):
        model.cbc_run_spp_grasp()
    assert model.objective_value is None
