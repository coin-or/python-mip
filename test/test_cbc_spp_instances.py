from pathlib import Path

import pytest

from mip import CBC, EQUAL, GREATER_OR_EQUAL, LESS_OR_EQUAL, Model, OptimizationStatus


DATA = Path(__file__).parent / "data"
INSTANCES = [
    ("rmp05", 11004.3355),
    ("rmp06", 37607.783),
    ("rmp08", 30151.5533),
]


def load_model(name):
    model = Model(solver_name=CBC)
    model.verbose = 0
    model.read(str(DATA / (name + ".mps.gz")))
    model.threads = 1
    return model


def reference_values(model, name):
    lines = (DATA / (name + ".sol")).read_text().splitlines()[1:]
    selected = {parts[1]: float(parts[2]) for parts in map(str.split, lines)}
    assert len(selected) == len(lines)
    names = {var.name for var in model.vars}
    assert selected.keys() <= names
    return [selected.get(var.name, 0.0) for var in model.vars]


def assert_feasible(model, values):
    assert len(values) == model.num_cols
    for var, value in zip(model.vars, values):
        assert var.lb - 1e-6 <= value <= var.ub + 1e-6
        assert value == pytest.approx(round(value), abs=1e-6)
    for constr in model.constrs:
        expr = constr.expr
        lhs = expr.const + sum(coef * values[var.idx] for var, coef in expr.expr.items())
        if expr.sense == EQUAL:
            assert lhs == pytest.approx(0, abs=1e-6)
        elif expr.sense == LESS_OR_EQUAL:
            assert lhs <= 1e-6
        elif expr.sense == GREATER_OR_EQUAL:
            assert lhs >= -1e-6
        else:
            pytest.fail(f"Unknown constraint sense {expr.sense!r}")
    return model.objective_const + sum(var.obj * values[var.idx] for var in model.vars)


def configure_clique_strengthening(model, mode):
    for name, value in (
        ("boundPropLevel", "off"),
        ("coefStrengthening", "off"),
        ("rowReductions", "off"),
        ("preRootKnapsackCuts", "off"),
        ("clqStrengthen", mode),
    ):
        model.cbc_set_parameter(name, value)


@pytest.mark.parametrize("name,optimum", INSTANCES)
def test_clique_strengthening_can_be_disabled(name, optimum):
    model = load_model(name)
    original_size = (model.num_rows, model.num_nz)
    configure_clique_strengthening(model, "off")
    assert model.cbc_strengthen() == OptimizationStatus.LOADED
    assert (model.num_rows, model.num_nz) == original_size
    assert assert_feasible(model, reference_values(model, name)) == pytest.approx(
        optimum, abs=1e-6, rel=0
    )


@pytest.mark.parametrize("name,optimum", INSTANCES)
@pytest.mark.parametrize("strengthen", [False, True])
def test_spp_instances(name, optimum, strengthen):
    original = load_model(name)
    model = load_model(name)
    reference = reference_values(original, name)
    assert assert_feasible(original, reference) == pytest.approx(
        optimum, abs=1e-6, rel=0
    )

    if strengthen:
        configure_clique_strengthening(model, "before")
        assert model.cbc_strengthen() == OptimizationStatus.LOADED
        assert model.num_rows < original.num_rows
        assert model.num_cols == original.num_cols
        assert assert_feasible(model, reference) == pytest.approx(
            optimum, abs=1e-6, rel=0
        )

    for parameter, value in (
        ("randomCbcSeed", 42),
        ("sppGraspWork", 2),
        ("sppGraspTime", 5),
        ("sppGraspIterations", 500),
        ("sppGraspNoImprove", 100),
    ):
        model.cbc_set_parameter(parameter, value)

    events = []
    model.cbc_progress_callback = events.append
    assert model.cbc_run_spp_grasp() == OptimizationStatus.FEASIBLE
    assert model.objective_bound is None
    assert any(event.kind == "incumbent" for event in events)
    values = [var.x for var in model.vars]
    objective = assert_feasible(original, values)
    assert objective == pytest.approx(model.objective_value, abs=1e-6, rel=0)
    assert objective >= optimum - 1e-6

    model.cbc_progress_callback = None
    model.max_mip_gap = 0
    model.max_mip_gap_abs = 0
    assert model.optimize(max_seconds=15) == OptimizationStatus.OPTIMAL
    assert model.objective_value == pytest.approx(optimum, abs=1e-6, rel=0)
    assert model.objective_bound == pytest.approx(optimum, abs=1e-6, rel=0)
    assert assert_feasible(original, [var.x for var in model.vars]) == pytest.approx(
        optimum, abs=1e-6, rel=0
    )
