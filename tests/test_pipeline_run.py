"""run_pickup runs the former cell-8 stages in the cell's order (rollout step 9)."""
from magpie_control.pipeline import run


def test_stage_order_matches_the_former_cell():
    names = []
    for stage in run.STAGES:
        names.append(f"{stage.__module__.rsplit('.', 1)[-1]}.{stage.__name__}")
    assert names == ["context.prepare", "detect.run", "estimate_force.run", "localise.run",
                     "choose_angle.run", "grasp.run", "grasp.lift", "wrap_up.run"]


def test_run_pickup_passes_the_namespace_to_every_stage_in_order(monkeypatch):
    calls = []

    def make_recorder(label):
        def recorder(ns):
            calls.append((label, ns))
        return recorder

    recorders = [make_recorder(index) for index in range(len(run.STAGES))]
    monkeypatch.setattr(run, "STAGES", recorders)
    namespace = {"marker": True}
    run.run_pickup(namespace)
    assert [label for label, _ in calls] == list(range(len(recorders)))
    for _, passed in calls:
        assert passed is namespace


def test_each_stage_body_runs_in_the_namespace():
    # every stage module keeps its code in a no-argument _*_stage function
    import inspect
    for stage in run.STAGES:
        module = inspect.getmodule(stage)
        private_name = "_run_stage" if stage.__name__ == "run" else f"_{stage.__name__}_stage"
        stage_function = getattr(module, private_name)
        assert stage_function.__code__.co_argcount == 0
        assert stage_function.__closure__ is None
