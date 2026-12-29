CBC standalone heuristics and progress
======================================

CBC can strengthen a MIP and run its set-partitioning/packing GRASP
heuristic without solving an LP relaxation. These operations require CBC
from cbcbox 2.938 or later and are specific to the CBC backend.

.. code-block:: python

    from mip import CBC, Model, OptimizationStatus

    m = Model(solver_name=CBC)
    m.read("instance.mps.gz")
    m.threads = 1
    m.cbc_set_parameter("randomCbcSeed", 42)
    m.cbc_set_parameter("sppGraspWork", 20)
    m.cbc_set_parameter("sppGraspIterations", 1000)
    m.cbc_set_parameter("sppGraspNoImprove", 200)
    m.cbc_set_parameter("sppGraspTime", 10)

    # Optional: modifies the formulation in place.
    if m.cbc_strengthen() != OptimizationStatus.INFEASIBLE:
        if m.cbc_run_spp_grasp() == OptimizationStatus.FEASIBLE:
            print("heuristic objective:", m.objective_value)
        m.optimize()  # CBC can use the retained incumbent

Strengthening may tighten bounds or coefficients, delete or merge rows, and
add cuts; it preserves column indices and the integer-feasible set, not
necessarily the original LP relaxation. Existing constraint references are
reindexed, with deleted constraints assigned index -1. Do not query deleted
constraints. Any previous solution is discarded. The heuristic returns
``FEASIBLE`` when an incumbent is available, even if it was already present;
this is not an optimality proof. Otherwise it returns ``NO_SOLUTION_FOUND``.
SOS and lazy constraints are not supported by standalone SppGrasp.

Useful CBC parameters
---------------------

``cbc_set_parameter(name, value)`` passes a CBC command-line parameter to the
native solver. CBC validates most parameter names and values only when the
operation executes, so check solver output when experimenting. Parameters
belong to the solver instance: set them after ``read()``, which replaces it.
They are not copied by ``Model.copy()`` or retained by ``clear()``.

* ``sppGraspWork`` sets the per-restart deterministic work budget in millions
  of operations (0 means unlimited). ``sppGraspIterations`` limits LNS
  iterations per standalone restart, and ``sppGraspNoImprove`` stops after
  that many non-improving iterations (0 means unlimited).
* ``sppGraspTime`` is a per-call safety limit in seconds. Reaching it can make
  results machine-dependent. ``randomCbcSeed`` controls the restart streams;
  seed 0 uses the time of day. ``sppGraspThreads`` caps parallel restarts;
  0 uses all configured CBC threads, while the default is 1. Set ``m.threads``
  as well when requesting parallel restarts.
* ``sppGraspArtificial`` controls the penalty for temporary artificial slack
  columns; 0 disables them. Only solutions without artificial columns are
  retained.
* ``boundPropLevel`` and ``boundPropMaxRounds`` control bound propagation;
  ``clqStrengthen`` controls clique strengthening; ``coefStrengthening``,
  ``rowReductions`` and ``preRootKnapsackCuts`` control the other pre-root
  stages. The standalone action applies the enabled stages even if
  ``preRootLPStrenghtening`` is off: that switch controls automatic
  strengthening during a subsequent solve.

See the CBC parameter documentation for defaults, allowed values and further
controls. A later ``optimize()`` applies Python-MIP's own solver settings as
well, which can override overlapping CBC settings.

Progress callbacks
------------------

Set ``m.cbc_progress_callback`` to a callable to receive :class:`mip.CbcProgress`
snapshots during standalone SppGrasp and MIP optimization. Each snapshot has
``kind`` (``incumbent``, ``bound``, ``tick`` or ``final``), ``seconds``,
``primal``, ``dual``, ``gap``, ``nodes`` and ``source``. Bounds and gap are
``None`` when unavailable. The gap is
``abs(primal-dual)/max(abs(primal),abs(dual))``, or zero when both are zero.
Standalone SppGrasp does not compute a dual bound.
When a MIP solve stops before completing its initial LP, its dual bound may
also be unavailable; in that case ``objective_bound`` and the final event's
``dual`` are ``None``.

.. code-block:: python

    def monitor(event):
        print(event.seconds, event.kind, event.primal, event.dual)
        return False  # return True to request an early stop

    m.cbc_progress_callback = monitor
    m.cbc_set_parameter("progressMinChange", 0.0001)
    m.cbc_set_parameter("progressInterval", 1)
    m.optimize(max_seconds=60)
    m.cbc_progress_callback = None

CBC serializes callback invocations, but they may come from solver threads.
Return quickly and do not modify the model inside the callback; use the
snapshot rather than model solution properties for live values. Returning a
truthy value requests a stop at the next available checkpoint; exceptions
also request a stop and are re-raised after the native operation returns.
The final MIP event is delivered after CBC returns and its solution has been
collected, so a stop request from that event has no effect. Progress event
times can include an earlier standalone strengthening/heuristic preparation.
``progressMinChange`` sets the minimum relative dual-bound improvement;
``progressInterval`` sets the heartbeat interval in seconds (0 disables it).

Alternatively, ``m.store_search_progress_log = True`` stores bound snapshots
in ``m.search_progress_log`` during ``optimize()``. For maximization the log's
first bound is the primal lower bound, and the second is the dual upper bound.
