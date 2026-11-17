"""run_in_namespace must behave like running the code as a notebook cell (rollout step 9)."""
import threading

from magpie_control.pipeline.context import run_in_namespace


def stage_that_writes():
    global written, counter
    written = "from the stage"
    counter = counter + 1


def stage_that_checks_globals():
    global seen_flag, missing_flag
    seen_flag = 'flag' in globals()
    missing_flag = 'never_defined' in globals()


def stage_that_defines_a_helper():
    global tick, ticks

    def tick(label):
        global last_label
        last_label = label
        ticks.append(label)
    ticks = []


def stage_that_uses_the_helper():
    tick("second stage")


def stage_with_thread():
    global worker_thread, thread_result

    def worker():
        thread_result["value"] = late_value
    thread_result = {}
    worker_thread = threading.Thread(target=worker)


def test_reads_and_writes_use_the_namespace():
    namespace = {"counter": 41}
    run_in_namespace(stage_that_writes, namespace)
    assert namespace["written"] == "from the stage"
    assert namespace["counter"] == 42
    assert "written" not in globals()


def test_globals_inside_a_stage_is_the_namespace():
    namespace = {"flag": True}
    run_in_namespace(stage_that_checks_globals, namespace)
    assert namespace["seen_flag"] is True
    assert namespace["missing_flag"] is False


def test_helpers_defined_in_one_stage_work_in_the_next():
    namespace = {}
    run_in_namespace(stage_that_defines_a_helper, namespace)
    run_in_namespace(stage_that_uses_the_helper, namespace)
    assert namespace["ticks"] == ["second stage"]
    assert namespace["last_label"] == "second stage"


def test_names_come_from_the_namespace_not_this_module():
    # the stage uses `threading`; like notebook code it must find it in the namespace
    # (an earlier cell's import), not in the module that holds the stage code
    namespace = {}
    try:
        run_in_namespace(stage_with_thread, namespace)
        raised = False
    except NameError:
        raised = True
    assert raised


def test_threads_see_values_set_later_in_the_namespace():
    namespace = {"threading": threading}
    run_in_namespace(stage_with_thread, namespace)
    namespace["late_value"] = "set after the thread was created"
    namespace["worker_thread"].start()
    namespace["worker_thread"].join()
    assert namespace["thread_result"]["value"] == "set after the thread was created"


def test_builtins_available_in_a_bare_namespace():
    namespace = {"counter": 0}
    run_in_namespace(stage_that_writes, namespace)
    assert "__builtins__" in namespace
