from __future__ import annotations
import logging
from os import environ
from os.path import isfile
from typing import Any, Self
import numbers
import mip

try:
    from ._version import __version__
except ImportError:
    __version__ = "unknown"

logger = logging.getLogger(__name__)

try:
    import numpy as np
except ImportError:
    np = None
    logger.debug("Numpy not available", exc_info=True)


class Model:
    """Mixed Integer Programming Model

    This is the main class, providing methods for building, optimizing,
    querying optimization results and re-optimizing Mixed-Integer Programming
    Models.

    To check how models are created please see the
    :ref:`examples <chapExamples>` included.

    Attributes:
        vars(mip.VarList): list of problem variables (:class:`~mip.Var`)
        constrs(mip.ConstrList): list of constraints (:class:`~mip.Constr`)

    Examples:
        >>> from mip import Model, MAXIMIZE, CBC, INTEGER, OptimizationStatus
        >>> model = Model(sense=MAXIMIZE, solver_name=CBC)
        >>> x = model.add_var(name='x', var_type=INTEGER, lb=0, ub=10)
        >>> y = model.add_var(name='y', var_type=INTEGER, lb=0, ub=10)
        >>> model += x + y <= 10
        >>> model.objective = x + y
        >>> status = model.optimize(max_seconds=2)
        >>> status == OptimizationStatus.OPTIMAL
        True
    """

    def __init__(
        self: "Model",
        name: str = "",
        sense: str = mip.MINIMIZE,
        solver_name: str = "",
        solver: mip.Solver | None = None,
    ):
        """Model constructor

        Creates a Mixed-Integer Linear Programming Model. The default model
        optimization direction is Minimization. To store and optimize the model
        the MIP package automatically searches and connects in runtime to the
        solver library installed on your computer. CBC, Gurobi, HiGHS and SCIP
        are supported. Gurobi or CBC is automatically selected,
        but you can force the selection of a specific solver with the parameter
        solver_name.

        Args:
            name (str): model name
            sense (str): mip.MINIMIZATION ("MIN") or mip.MAXIMIZATION ("MAX")
            solver_name(str): CBC, Gurobi, HiGHS or SCIP; automatically selects
                Gurobi or CBC if not informed
            solver(mip.Solver): a (:class:`~mip.Solver`) object; note that
                if this argument is provided, solver_name will be ignored
        """
        self._ownSolver = True
        # initializing variables with default values
        self.solver_name = solver_name
        self.solver = solver  # type: mip.Solver | None

        # reading solver_name from an environment variable (if applicable)
        if not solver:
            if not self.solver_name and "solver_name" in environ:
                self.solver_name = environ["solver_name"]
            if not self.solver_name and "solver_name".upper() in environ:
                self.solver_name = environ["solver_name".upper()]

            # creating a solver instance
            if self.solver_name.upper() in ["GUROBI", "GRB"]:
                import mip.gurobi

                self.solver = mip.gurobi.SolverGurobi(self, name, sense)
            elif self.solver_name.upper() == "CBC":
                import mip.cbc

                self.solver = mip.cbc.SolverCbc(self, name, sense)
            elif self.solver_name.upper() == "HIGHS":
                import mip.highs

                self.solver = mip.highs.SolverHighs(self, name, sense)
            elif self.solver_name.upper() == "SCIP":
                import mip.scip

                self.solver = mip.scip.SolverScip(self, name, sense)
            else:
                import mip.gurobi

                if mip.gurobi.has_gurobi:
                    self.solver = mip.gurobi.SolverGurobi(self, name, sense)
                    self.solver_name = mip.GUROBI
                else:
                    import mip.cbc

                    self.solver = mip.cbc.SolverCbc(self, name, sense)
                    self.solver_name = mip.CBC

        # list of constraints and variables
        self.constrs = mip.ConstrList(self)
        self.vars = mip.VarList(self)

        self._status = mip.OptimizationStatus.LOADED

        # initializing additional control variables
        self.__cuts = -1
        self.__cut_passes = -1
        self.__clique = -1
        self.__preprocess = -1
        self.__cuts_generator = None
        self.__lazy_constrs_generator = None
        self.__start = None
        self.__threads = 0
        self.__lp_method = mip.LP_Method.AUTO
        self.__lp_reopt_method = mip.LP_Method.AUTO
        self.__lp_reopt_presolve = None
        self.__lp_reopt_perturbation = -1
        self.__n_cols = 0
        self.__n_rows = 0
        self.__gap = mip.INF
        self.__store_search_progress_log = False
        self.__plog = mip.ProgressLog()
        self.cbc_progress_callback = None
        self.__integer_tol = 1e-6
        self.__infeas_tol = 1e-6
        self.__opt_tol = 1e-6
        self.__max_mip_gap = 1e-4
        self.__max_mip_gap_abs = 1e-10
        self.__seed = 0
        self.__round_int_vars = True
        self.__sol_pool_size = 10
        self.__max_seconds_same_incumbent = mip.INF
        self.__max_nodes_same_incumbent = mip.INF

    def __del__(self: "Model"):
        del self.solver

    def _iadd_tensor_element(
        self: "Model",
        tensor: mip.LinExprTensor,
        element: mip.LinExpr | mip.CutPool | mip.Numeric | bool,
        index: tuple[int, ...] = None,
        label: str = None,
    ):
        # the tensor could contain LinExpr or constraints
        if isinstance(element, mip.LinExpr) and element.sense == 0 and tensor.size > 1:
            raise Exception("Only scalar objective functions are allowed")

        # if the problem is sparse, it is common to have multiple boolean elements in constraints, we should ignore those
        if isinstance(element, mip.LinExpr) or isinstance(element, mip.CutPool):
            if index and label:
                scalar_label = "%s_%s" % (label, ("_".join(map(str, index))))
                scalar = (element, scalar_label)
            else:
                scalar = element

            self.__iadd__(scalar)

    def __iadd__(self: "Model", other) -> Self:
        if isinstance(other, mip.LinExpr):
            if len(other.sense) == 0:
                # adding objective function components
                self.objective = other
            else:
                # adding constraint
                self.add_constr(other)
        elif isinstance(other, tuple):
            if len(other) == 2:
                if isinstance(other[0], mip.LinExpr) and isinstance(other[1], str):
                    if len(other[0].sense) == 0:
                        self.objective = other[0]
                    else:
                        self.add_constr(other[0], other[1])
                elif isinstance(other[0], mip.LinExprTensor) and isinstance(
                    other[1], str
                ):
                    if np is None:
                        raise ModuleNotFoundError(
                            "You need to install package numpy to use tensors"
                        )
                    for index, element in np.ndenumerate(other[0]):
                        # add all elements of the tensor
                        self._iadd_tensor_element(other[0], element, index, other[1])
                else:
                    raise TypeError(
                        "tuple with types {} and {} not supported.".format(
                            type(other[0]), type(other[1])
                        )
                    )
            else:
                raise TypeError("tuple with len {} not supported".format(len(other)))
        elif isinstance(other, mip.CutPool):
            for cut in other.cuts:
                self.add_constr(cut)
        elif isinstance(other, mip.LinExprTensor):
            if np is None:
                raise ModuleNotFoundError(
                    "You need to install package numpy to use tensors"
                )
            for element in other.flat:
                self._iadd_tensor_element(other, element)
        else:
            raise TypeError("type {} not supported".format(type(other)))

        return self

    def add_var(
        self: "Model",
        name: str = "",
        lb: mip.Numeric = 0.0,
        ub: mip.Numeric = mip.INF,
        obj: mip.Numeric = 0.0,
        var_type: str = mip.CONTINUOUS,
        column: "mip.Column" = None,
    ) -> "mip.Var":
        """Creates a new variable in the model, returning its reference

        Args:
            name (str): variable name (optional)
            lb (mip.Numeric): variable lower bound, default 0.0
            ub (mip.Numeric): variable upper bound, default infinity
            obj (mip.Numeric): coefficient of this variable in the objective
              function, default 0
            var_type (str): CONTINUOUS ("C"), BINARY ("B") or INTEGER ("I")
            column (mip.Column): constraints where this variable will appear,
                necessary only when constraints are already created in
                the model and a new variable will be created.

        Examples:

            To add a variable :code:`x` which is continuous and greater or
            equal to zero to model :code:`m`::

                x = m.add_var()

            The following code adds a vector of binary variables
            :code:`x[0], ..., x[n-1]` to the model :code:`m`::

                x = [m.add_var(var_type=BINARY) for i in range(n)]

        :rtype: mip.Var
        """
        return self.vars.add(name, lb, ub, obj, var_type, column)

    def add_vars(
        self: "Model",
        n: int,
        name: str = "",
        lb: mip.Numeric = 0.0,
        ub: mip.Numeric = mip.INF,
        obj: mip.Numeric = 0.0,
        var_type: str = mip.CONTINUOUS,
    ) -> list["mip.Var"]:
        """Creates *n* variables at once, returning a list of :class:`~mip.Var`.

        This is a faster alternative to calling :meth:`add_var` in a loop when
        all variables share the same bounds, objective coefficient and type.

        Args:
            n (int): number of variables to create
            name (str): optional name prefix; variables will be named
                ``name_0``, ``name_1``, …, ``name_{n-1}`` when provided
            lb (mip.Numeric): lower bound (default 0)
            ub (mip.Numeric): upper bound (default infinity)
            obj (mip.Numeric): objective coefficient (default 0)
            var_type (str): CONTINUOUS, BINARY or INTEGER

        Example::

            x = m.add_vars(n * n, var_type=BINARY)

        :rtype: list[mip.Var]
        """
        return self.vars.add_vars(n, name, lb, ub, obj, var_type)

    def add_var_tensor(
        self: "Model", shape: tuple[int, ...], name: str, **kwargs
    ) -> mip.LinExprTensor:
        """Creates new variables in the model, arranging them in a numpy
        tensor and returning its reference

        Args:
            shape (tuple[int, ...]): shape of the numpy tensor
            name (str): variable name
            **kwargs: all other named arguments will be used as
              :meth:`~mip.Model.add_var` arguments

        Examples:

            To add a tensor of variables :code:`x` with shape (3, 5) and which
            is continuous in any variable and have all values greater or equal
            to zero to model :code:`m`::

                x = m.add_var_tensor((3, 5), "x")

        :rtype: mip.LinExprTensor
        """
        if np is None:
            raise ModuleNotFoundError(
                "You need to install package numpy in order to use tensors"
            )

        def _add_tensor(m, shape, name, **kwargs):
            assert name is not None
            assert len(shape) > 0

            if len(shape) == 1:
                return [
                    m.add_var(name=("%s_%d" % (name, i)), **kwargs)
                    for i in range(shape[0])
                ]
            return [
                _add_tensor(m, shape[1:], name=("%s_%d" % (name, i)), **kwargs)
                for i in range(shape[0])
            ]

        return np.array(_add_tensor(self, shape, name, **kwargs)).view(mip.LinExprTensor)

    def add_constr(
        self: "Model",
        lin_expr: "mip.LinExpr",
        name: str = "",
        priority: "mip.constants.ConstraintPriority" = None,
    ) -> "mip.Constr":
        r"""Creates a new constraint (row).

        Adds a new constraint to the model, returning its reference.

        Args:
            lin_expr(mip.LinExpr): linear expression
            name(str): optional constraint name, used when saving model to
              lp or mps files
            priority(mip.constants.ConstraintPriority): optional constraint
              priority

        Examples:

        The following code adds the constraint :math:`x_1 + x_2 \leq 1`
        (x1 and x2 should be created first using
        :meth:`~mip.Model.add_var`)::

            m += x1 + x2 <= 1

        Which is equivalent to::

            m.add_constr( x1 + x2 <= 1 )

        Summation expressions can be used also, to add the constraint \
        :math:`\displaystyle \sum_{i=0}^{n-1} x_i = y` and name this \
        constraint :code:`cons1`::

            m += xsum(x[i] for i in range(n)) == y, "cons1"

        Which is equivalent to::

            m.add_constr( xsum(x[i] for i in range(n)) == y, "cons1" )

        :rtype: mip.Constr
        """

        if isinstance(lin_expr, bool):
            raise mip.InvalidLinExpr(
                "A boolean (true/false) cannot be used as a constraint."
            )

        return self.constrs.add(lin_expr, name, priority)

    def add_lazy_constr(self: "Model", expr: "mip.LinExpr"):
        """Adds a lazy constraint

        A lazy constraint is a constraint that is only inserted
        into the model after the first integer solution that violates
        it is found. When lazy constraints are used a restricted
        pre-processing is executed since the complete model is not
        available at the beginning. If the number of lazy constraints
        is too large then they can be added during the search process
        by implementing a
        :class:`~mip.ConstrsGenerator` and setting the
        property :attr:`~mip.Model.lazy_constrs_generator` of
        :class:`Model`.

        Args:
            expr(mip.LinExpr): the linear constraint
        """
        self.solver.add_lazy_constr(expr)

    def add_sos(self: "Model", sos: list[tuple["mip.Var", mip.Numeric]], sos_type: int):
        r"""Adds an Special Ordered Set (SOS) to the model

        An explanation on Special Ordered Sets is provided :ref:`here <chapSOS>`.


        Args:
            sos(list[tuple[Var, mip.Numeric]]):
                list including variables (not necessarily binary) and
                respective weights in the model
            sos_type(int):
                1 for Type 1 SOS, where at most one of the binary
                variables can be set to one and 2 for Type 2 SOS, where at
                most two variables from the list may be selected. In type
                2 SOS the two selected variables will be consecutive in
                the list.
        """
        self.solver.add_sos(sos, sos_type)

    def clear(self: "Model"):
        """Clears the model

        Variables and constraints are reset and a new solver is instantiated.
        Model parameters and cut/lazy-constraint generators are retained.
        The solution, MIP start and search progress log are discarded.
        Generators must look up variables in the current model, e.g. with
        ``var_by_name``, rather than retain references to cleared variables.
        """
        # creating a new solver instance
        previous_solver = self.solver
        sense = self.sense

        if self.solver_name.upper() in ["GRB", "GUROBI"]:
            import mip.gurobi

            self.solver = mip.gurobi.SolverGurobi(self, self.name, sense)
        elif self.solver_name.upper() == "CBC":
            import mip.cbc

            self.solver = mip.cbc.SolverCbc(self, self.name, sense)
        elif self.solver_name.upper() == "HIGHS":
            import mip.highs

            self.solver = mip.highs.SolverHighs(self, self.name, sense)
        elif self.solver_name.upper() == "SCIP":
            import mip.scip

            self.solver = mip.scip.SolverScip(self, self.name, sense)
        else:
            # checking which solvers are available
            import mip.gurobi

            if mip.gurobi.has_gurobi:
                self.solver = mip.gurobi.SolverGurobi(self, self.name, sense)
                self.solver_name = mip.GUROBI
            else:
                import mip.cbc

                self.solver = mip.cbc.SolverCbc(self, self.name, sense)
                self.solver_name = mip.CBC

        # list of constraints and variables
        self.constrs = mip.ConstrList(self)
        self.vars = mip.VarList(self)

        previous_solver._copy_settings(self.solver)

        self.__start = []
        self._status = mip.OptimizationStatus.LOADED
        self.__gap = mip.INF
        self.__plog = mip.ProgressLog()

    def copy(self: "Model", solver_name: str = "") -> "Model":
        """Creates a copy of the current model

        Args:
            solver_name(str): solver name (optional)

        :rtype: Model

        Returns:
            clone of current model
        """
        if not solver_name:
            solver_name = self.solver_name
        copy = Model(self.name, self.sense, solver_name)

        # adding variables
        for v in self.vars:
            copy.add_var(name=v.name, lb=v.lb, ub=v.ub, obj=v.obj, var_type=v.var_type)

        # adding constraints
        for c in self.constrs:
            orig_expr = c.expr
            priority = c.priority
            expr = mip.LinExpr(const=orig_expr.const, sense=orig_expr.sense)
            for var, value in orig_expr.expr.items():
                expr.add_term(self.vars[var.idx], value)
            copy.add_constr(lin_expr=expr, name=c.name, priority=priority)

        # setting objective function"s constant
        copy.objective_const = self.objective_const

        return copy

    def constr_by_name(self: "Model", name: str) -> "mip.Constr" | None:
        """Queries a constraint by its name

        Args:
            name(str): constraint name

        :rtype: mip.Constr | None

        Returns:
            constraint or None if not found
        """
        cidx = self.solver.constr_get_index(name)
        if cidx < 0 or cidx > len(self.constrs):
            return None
        return self.constrs[cidx]

    def var_by_name(self: "Model", name: str) -> "mip.Var" | None:
        """Searchers a variable by its name

        :rtype: mip.Var | None

        Returns:
            Variable or None if not found
        """
        v = self.solver.var_get_index(name)
        if v < 0 or v > len(self.vars):
            return None
        return self.vars[v]

    def clique_merge(self, constrs: list["mip.Constr"] | None = None):
        r"""This procedure searches for constraints with conflicting variables
        and attempts to group these constraints in larger constraints with all
        conflicts merged.

        For example, if your model has the following constraints:

        .. math::

            x_1 + x_2   \leq 1

            x_2 + x_3   \leq 1

            x_1 + x_3   \leq 1

        Then they can all be removed and replaced by the stronger inequality:

        .. math::

            x_1 + x_2 + x_3 \leq 1

        Args:
            constrs (list[mip.Constr] | None): constraints that should be checked for
              merging. All constraints will be checked if :code:`constrs` is None.

        """
        self.solver.clique_merge(constrs)
        self.constrs.update_constrs(self.solver.num_rows())

    def generate_cuts(
        self: "Model",
        cut_types: list["mip.CutType"] | None = None,
        depth: int = 0,
        npass: int = 0,
        max_cuts: int = 8192,
        min_viol: float = 1e-4,
    ) -> mip.CutPool:
        """Tries to generate cutting planes for the current fractional
        solution. To optimize only the linear programming relaxation and not
        discard integrality information from variables you must call first
        :code:`model.optimize(relax=True)`.

        This method only works with the CBC mip solver, as Gurobi does not
        supports calling only cut generators.

        Args:
            cut_types (list[CutType]): types of cuts that can be generated, if
                an empty list is specified then all available cut generators
                will be called.
            depth: depth of the search tree, when informed the cut generator
                may decide to generate more/less cuts depending on the depth.
            max_cuts(int): cut separation will stop when at least max_cuts
                violated cuts were found.
            min_viol(float): cuts which are not violated by at least min_viol
                will be discarded.


        :rtype: mip.CutPool
        """
        if self.status != mip.OptimizationStatus.OPTIMAL:
            raise mip.SolutionNotAvailable()

        return self.solver.generate_cuts(cut_types, depth, npass, max_cuts, min_viol)

    @property
    def conflict_graph(self: "Model") -> "mip.ConflictGraph":
        """: Returns the :class:`~mip.ConflictGraph` of a MIP model.

        :rtype: mip.ConflictGraph
        """

        return mip.ConflictGraph(self)

    def _cbc_solver(self):
        from mip.cbc import SolverCbc

        if not isinstance(self.solver, SolverCbc):
            raise NotImplementedError("This operation is only available with CBC")
        return self.solver

    def cbc_set_parameter(self, name: str, value):
        """Set a CBC command-line parameter for subsequent CBC operations.

        CBC validates most names and values when an operation runs, not here.
        Use full parameter names and consult CBC's parameter documentation.
        Settings are specific to this solver instance and are not copied.
        """
        value = str(value)
        if not isinstance(name, str) or not name.strip() or not value.strip():
            raise ValueError("CBC parameter names and values must not be empty")
        self._cbc_solver().set_cbc_parameter(name, value)

    def cbc_strengthen(self) -> mip.OptimizationStatus:
        """Strengthen this model in place without solving an LP.

        Rows may be changed, removed, or added. Existing constraint references
        are reindexed; deleted constraints get index -1. Variables retain their
        indices. The previous solution is discarded. Returns LOADED on success
        or INFEASIBLE if CBC proves infeasibility.
        """
        solver = self._cbc_solver()
        solver.set_num_threads(self.threads)
        result = solver.strengthen_model()
        self._status = (
            mip.OptimizationStatus.INFEASIBLE
            if result
            else mip.OptimizationStatus.LOADED
        )
        self.__gap = mip.INF
        self.__plog = mip.ProgressLog()
        return self._status

    def cbc_run_spp_grasp(self) -> mip.OptimizationStatus:
        """Run CBC's SppGrasp heuristic without solving an LP.

        Returns FEASIBLE if an incumbent is available, otherwise
        NO_SOLUTION_FOUND. A feasible result does not prove optimality;
        CBC retains it for a subsequent solve. SOS and lazy constraints are
        unsupported. This heuristic is intended for set packing/partitioning.
        """
        solver = self._cbc_solver()
        solver.set_num_threads(self.threads)
        try:
            solver.run_spp_grasp()
        except BaseException:
            self._status = mip.OptimizationStatus.LOADED
            self.__gap = mip.INF
            self.__plog = mip.ProgressLog()
            raise
        self._status = (
            mip.OptimizationStatus.FEASIBLE
            if solver.get_num_solutions()
            else mip.OptimizationStatus.NO_SOLUTION_FOUND
        )
        self.__gap = mip.INF
        self.__plog = mip.ProgressLog()
        return self._status

    @property
    def cbc_progress_callback(self):
        """CBC progress callable, or None to disable.

        The callable receives a :class:`~mip.CbcProgress` snapshot and may
        return a truthy value to request termination. CBC serializes callbacks,
        but may invoke them on a solver thread. Return quickly and do not
        modify the model inside the callback. Exceptions stop the operation and
        are re-raised afterwards.
        """
        return self.__cbc_progress_callback

    @cbc_progress_callback.setter
    def cbc_progress_callback(self, callback):
        if callback is not None and not callable(callback):
            raise TypeError("cbc_progress_callback must be callable or None")
        self.__cbc_progress_callback = callback

    def optimize(
        self: "Model",
        max_seconds: mip.Numeric = mip.INF,
        max_nodes: int = mip.INT_MAX,
        max_solutions: int = mip.INT_MAX,
        max_seconds_same_incumbent: mip.Numeric = mip.INF,
        max_nodes_same_incumbent: int = mip.INT_MAX,
        relax: bool = False,
        lp_preprocess: bool = False,
    ) -> mip.OptimizationStatus:
        """Optimizes current model

        Optimizes current model, optionally specifying processing limits.

        To optimize model :code:`m` within a processing time limit of
        300 seconds::

            m.optimize(max_seconds=300)

        Args:
            max_seconds (mip.Numeric): Maximum runtime in seconds (default: inf)
            max_nodes (int): Maximum number of nodes (default: inf)
            max_solutions (int): Maximum number of solutions (default: inf)
            max_seconds_same_incumbent (mip.Numeric): Maximum time in seconds
                that the search can go on if a feasible solution is available
                and it is not being improved
            max_nodes_same_incumbent (int): Maximum number of nodes
                that the search can go on if a feasible solution is available
                and it is not being improved
            relax (bool): if true only the linear programming relaxation will
                be solved, i.e. integrality constraints will be temporarily
                discarded.
            lp_preprocess (bool): when solving the LP relaxation (relax=True),
                apply fast combinatorial bound-tightening (knapsack-based) before
                the LP solve. Disabled by default to preserve the pure LP
                relaxation. When enabled, bounds may be tightened beyond the LP
                relaxation, which is useful in custom B&B node-solving loops but
                means the solution is no longer the unmodified LP relaxation.
                Only supported by the CBC backend; ignored by other solvers.

        Returns:
            optimization status, which can be OPTIMAL(0), ERROR(-1),
            INFEASIBLE(1), UNBOUNDED(2). When optimizing problems
            with integer variables some additional cases may happen,
            FEASIBLE(3) for the case when a feasible solution was found
            but optimality was not proved, INT_INFEASIBLE(4) for the case
            when the lp relaxation is feasible but no feasible integer
            solution exists and NO_SOLUTION_FOUND(5) for the case when
            an integer solution was not found in the optimization.

        :rtype: mip.OptimizationStatus

        """
        if not self.solver.num_cols():
            logger.warning("Model has no variables. Nothing to optimize.")
            return mip.OptimizationStatus.OTHER

        if self.__threads != 0:
            self.solver.set_num_threads(self.__threads)
        # self.solver.set_callbacks(branch_selector,
        # incumbent_updater, lazy_constrs_generator)
        self.solver.set_processing_limits(
            max_seconds,
            max_nodes,
            max_solutions,
            max_seconds_same_incumbent,
            max_nodes_same_incumbent,
        )

        try:
            self._status = self.solver.optimize(relax, lp_preprocess)
        except BaseException:
            self._status = mip.OptimizationStatus.LOADED
            self.__gap = mip.INF
            self.__plog = mip.ProgressLog()
            raise
        # has a solution
        if (
            self._status
            in (
                mip.OptimizationStatus.OPTIMAL,
                mip.OptimizationStatus.FEASIBLE,
            )
            and self.num_int > 0
        ):
            best = self.objective_value
            lb = self.objective_bound
            if lb is None or abs(best) <= 1e-10:
                self.__gap = mip.INF
            else:
                self.__gap = abs(best - lb) / abs(best)

        if self.store_search_progress_log:
            self.__plog.log = self.solver.get_log()
            self.__plog.instance = self.name

        return self._status

    def read(self: "Model", path: str):
        """Reads a MIP model or an initial feasible solution.

           One of  the following file name extensions should be used
           to define the contents of what will be loaded:

           :code:`.lp`
             mip model stored in the
             `LP file format <https://www.ibm.com/support/knowledgecenter/SSSA5P_12.9.0/ilog.odms.cplex.help/CPLEX/GettingStarted/topics/tutorials/InteractiveOptimizer/usingLPformat.html>`_

           :code:`.mps`
             mip model stored in the
             `MPS file format <https://en.wikipedia.org/wiki/MPS_(format)>`_

           :code:`.sol`
             initial integer feasible solution

           :code:`.bas`
             `optimal basis <http://lpsolve.sourceforge.net/5.5/bas-format.htm>`_ for the linear programming relaxation.

        Note: reading a new problem clears the current formulation, solution
        and MIP start, but retains Model parameters and cut/lazy-constraint
        generators. Generators must use variables from the newly loaded model.

        Args:
            path(str): file name
        """
        if not isfile(path):
            raise OSError(2, "File {} does not exists".format(path))

        if path.lower().endswith(".sol") or path.lower().endswith(".mst"):
            mip_start = load_mipstart(path)
            if not mip_start:
                raise FileNotFoundError(
                    "File {} does not contains a valid feasible \
                                 solution.".format(
                        path
                    )
                )
            var_list = []
            for name, value in mip_start:
                var = self.var_by_name(name)
                if var is not None:
                    var_list.append((var, value))
            if not var_list:
                raise ValueError(
                    "Invalid variable(s) name(s) in \
                                 mipstart file {}".format(
                        path
                    )
                )

            self.start = var_list
            return

        if path.lower().endswith(".bas"):
            if self.num_cols == 0:
                raise mip.ProgrammingError(
                    "Cannot load optimal LP basis for empty model."
                )
            self.solver.read(path)
            return

        # reading model
        model_ext = [".lp", ".mps", ".lp.gz", ".mps.gz"]

        fn_low = path.lower()
        for ext in model_ext:
            if fn_low.endswith(ext):
                self.clear()
                self.solver.read(path)
                self.vars.update_vars(self.solver.num_cols())
                self.constrs.update_constrs(self.solver.num_rows())
                return

        raise ValueError(
            "Use .lp, .mps, .sol or .mst as file extension \
                         to indicate the file format."
        )

    def relax(self: "Model"):
        """Relax integrality constraints of variables

        Changes the type of all integer and binary variables to
        continuous. Bounds are preserved.
        """
        self.solver.relax()

    def write(self: "Model", file_path: str):
        """Saves a MIP model or an initial feasible solution.

           One of  the following file name extensions should be used
           to define the contents of what will be saved:

           :code:`.lp`
             mip model stored in the
             `LP file format <https://www.ibm.com/support/knowledgecenter/SSSA5P_12.9.0/ilog.odms.cplex.help/CPLEX/GettingStarted/topics/tutorials/InteractiveOptimizer/usingLPformat.html>`_

           :code:`.mps`
             mip model stored in the
             `MPS file format <https://en.wikipedia.org/wiki/MPS_(format)>`_

           :code:`.sol`
             initial feasible solution

           :code:`.bas`
             `optimal basis <http://lpsolve.sourceforge.net/5.5/bas-format.htm>`_ for the linear programming relaxation.

        Args:
            file_path(str): file name
        """
        if file_path.lower().endswith(".sol") or file_path.lower().endswith(".mst"):
            if self.start:
                save_mipstart(self.start, file_path)
            else:
                mip_start = [(var, var.x) for var in self.vars if abs(var.x) >= 1e-8]
                save_mipstart(mip_start, file_path)
        elif (
            file_path.lower().endswith(".lp")
            or file_path.lower().endswith(".mps")
            or file_path.lower().endswith(".bas")
        ):
            self.solver.write(file_path)
        else:
            raise ValueError(
                "Use .lp, .mps, .sol or .mst as file extension \
                             to indicate the file format."
            )

    @property
    def objective_bound(self: "Model") -> mip.Numeric | None:
        """:A valid estimate computed for the optimal solution cost, lower
        bound in the case of minimization, equals to
        :attr:`~mip.Model.objective_value` if the optimal solution was found.
        """
        if self.status not in [
            mip.OptimizationStatus.OPTIMAL,
            mip.OptimizationStatus.FEASIBLE,
            mip.OptimizationStatus.NO_SOLUTION_FOUND,
            mip.OptimizationStatus.TRUNCATED,
        ]:
            return None

        return self.solver.get_objective_bound()

    @property
    def name(self: "Model") -> str:
        """:The problem (instance) name.

        This name should be used to identify the instance that this model
        refers, e.g.: productionPlanningMay19. This name is stored when
        saving (:meth:`~mip.Model.write`) the model in :code:`.LP`
        or :code:`.MPS` file formats.
        """
        return self.solver.get_problem_name()

    @name.setter
    def name(self: "Model", name: str):
        self.solver.set_problem_name(name)

    @property
    def objective(self: "Model") -> "mip.LinExpr":
        """The objective function of the problem as a linear expression.

        Examples:

            The following code adds all :code:`x` variables :code:`x[0],
            ..., x[n-1]`, to the objective function of model :code:`m`
            with the same cost :code:`w`::

                m.objective = xsum(w*x[i] for i in range(n))

            A simpler way to define the objective function is the use of the
            model operator += ::

                m += xsum(w*x[i] for i in range(n))

            Note that the only difference of adding a constraint is the lack of
            a sense and a rhs.

            :rtype: mip.LinExpr
        """
        return self.solver.get_objective()

    @objective.setter
    def objective(
        self: "Model",
        objective: mip.Numeric | "mip.Var" | "mip.LinExpr" | "mip.LinExprTensor",
    ):
        if isinstance(objective, numbers.Real):
            self.solver.set_objective(mip.LinExpr([], [], objective))
        elif isinstance(objective, mip.Var):
            self.solver.set_objective(mip.LinExpr([objective], [1]))
        elif isinstance(objective, mip.LinExpr):
            self.solver.set_objective(objective)
        elif isinstance(objective, mip.LinExprTensor):
            if np is None:
                raise ModuleNotFoundError(
                    "You need to install package numpy to use tensors"
                )
            if objective.size != 1:
                raise ValueError(
                    "objective set to tensor of shape {}, only scalars are allowed".format(
                        objective.shape
                    )
                )
            self.solver.set_objective(objective.flatten()[0])
        else:
            raise TypeError("type {} not supported".format(type(objective)))

    @property
    def verbose(self: "Model") -> int:
        """0 to disable solver messages printed on the screen, 1 to enable"""
        return self.solver.get_verbose()

    @verbose.setter
    def verbose(self: "Model", verbose: int):
        self.solver.set_verbose(verbose)

    @property
    def lp_method(self: "Model") -> mip.LP_Method:
        """Which  method should be used to solve the linear programming
        problem. If the problem has integer variables that this affects only
        the solution of the first linear programming relaxation.

        :rtype: mip.LP_Method
        """
        return self.__lp_method

    @lp_method.setter
    def lp_method(self: "Model", lpm: mip.LP_Method):
        self.__lp_method = lpm

    @property
    def lp_reopt_method(self) -> mip.LP_Method:
        """CBC algorithm for subsequent LP solves, independent of ``lp_method``.

        Accepts AUTO, DUAL, PRIMAL, BARRIER, or RACING. Simplex methods
        reuse the basis; barrier uses crossover. RACING requires at least two
        threads. Applies to ordinary MIP node/cut-loop resolves as well, but
        not specialized strong-branching hot starts or fast fathoming.
        CBC-only settings are retained across ``clear`` and ``read``; like
        other solver parameters, they are not copied by ``Model.copy``.
        """
        return self.__lp_reopt_method

    @lp_reopt_method.setter
    def lp_reopt_method(self, method: mip.LP_Method):
        methods = {
            mip.LP_Method.AUTO: "auto",
            mip.LP_Method.DUAL: "dual",
            mip.LP_Method.PRIMAL: "primal",
            mip.LP_Method.BARRIER: "barrier",
            mip.LP_Method.RACING: "racing",
        }
        if not isinstance(method, mip.LP_Method) or method not in methods:
            raise ValueError("Invalid CBC LP reoptimization method")
        self.solver.set_lp_reopt_parameter("reoptMethod", methods[method])
        self.__lp_reopt_method = method

    @property
    def lp_reopt_presolve(self) -> bool | None:
        """CBC reoptimization presolve: None inherits, False disables, True enables.

        Enabling presolve on every resolve may reduce warm-start benefits.
        """
        return self.__lp_reopt_presolve

    @lp_reopt_presolve.setter
    def lp_reopt_presolve(self, value: bool | None):
        if value is not None and not isinstance(value, bool):
            raise ValueError("lp_reopt_presolve must be None, True, or False")
        keyword = "auto" if value is None else "on" if value else "off"
        self.solver.set_lp_reopt_parameter("reoptPresolve", keyword)
        self.__lp_reopt_presolve = value

    @property
    def lp_reopt_perturbation(self) -> int:
        """CBC reoptimization perturbation: -1 inherits; 100 disables it."""
        return self.__lp_reopt_perturbation

    @lp_reopt_perturbation.setter
    def lp_reopt_perturbation(self, value: int):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not -5000 <= value <= 102
        ):
            raise ValueError(
                "lp_reopt_perturbation must be an integer from -5000 to 102"
            )
        self.solver.set_lp_reopt_parameter("reoptPertValue", str(value))
        self.__lp_reopt_perturbation = value

    @property
    def threads(self: "Model") -> int:
        r"""number of threads to be used when solving the problem.
        0 uses solver default configuration, -1 uses the number of available
        processing cores and :math:`\geq 1` uses the specified number of
        threads. An increased number of threads may improve the solution
        time but also increases the memory consumption."""
        return self.__threads

    @threads.setter
    def threads(self: "Model", threads: int):
        self.__threads = threads

    @property
    def sense(self: "Model") -> str:
        """The optimization sense

        Returns:
            the objective function sense, MINIMIZE (default) or (MAXIMIZE)
        """

        return self.solver.get_objective_sense()

    @sense.setter
    def sense(self: "Model", sense: str):
        self.solver.set_objective_sense(sense)

    @property
    def objective_const(self: "Model") -> float:
        """Returns the constant part of the objective function"""
        return self.solver.get_objective_const()

    @objective_const.setter
    def objective_const(self: "Model", objective_const: float):
        self.solver.set_objective_const(objective_const)

    @property
    def objective_value(self: "Model") -> mip.Numeric | None:
        """Objective function value of the solution found or None
        if model was not optimized
        """
        return self.solver.get_objective_value()

    @property
    def gap(self: "Model") -> float:
        r"""
        The optimality gap considering the cost of the best solution found
        (:attr:`~mip.Model.objective_value`)
        :math:`b` and the best objective bound :math:`l`
        (:attr:`~mip.Model.objective_bound`) :math:`g` is
        computed as: :math:`g=\\frac{|b-l|}{|b|}`.
        If no solution was found or if :math:`b=0` then :math:`g=\infty`.
        If the optimal solution was found then :math:`g=0`.
        """
        return self.__gap

    @property
    def search_progress_log(self: "Model") -> mip.ProgressLog:
        """:Log of bound improvements in the search.  The output of MIP
        solvers is a sequence of improving incumbent solutions (primal bound)
        and estimates for the optimal cost (dual bound). When the costs of
        these two bounds match the search is concluded. In truncated searches,
        the most common situation for hard problems, at the end of the search
        there is a :attr:`~mip.Model.gap` between these bounds. This property
        stores the detailed events of improving these bounds during the search
        process. Analyzing the evolution of these bounds you can see if you
        need to improve your solver w.r.t. the production of feasible
        solutions, by including an heuristic to produce a better initial
        feasible solution, for example, or improve the formulation with cutting
        planes, for example, to produce better dual bounds. To enable storing
        the :attr:`~mip.Model.search_progress_log` set
        :attr:`~mip.Model.store_search_progress_log` to True.

        :rtype: mip.ProgressLog
        """

        return self.__plog

    @property
    def store_search_progress_log(self: "Model") -> bool:
        """
        Wether :attr:`~mip.Model.search_progress_log` will be stored
        or not when optimizing. Default False. Activate it if you want to
        analyze bound improvements over time."""
        return self.__store_search_progress_log

    @store_search_progress_log.setter
    def store_search_progress_log(self: "Model", store: bool):
        self.__store_search_progress_log = store

    # def plot_bounds_evolution(self):
    #    import matplotlib.pyplot as plt
    #    log = self.search_progress_log
    #
    #    # plotting lower bound
    #    x = [a[0] for a in log]
    #    y = [a[1][0] for a in log]
    #    plt.plot(x, y)
    #    # plotting upper bound
    #    x = [a[0] for a in log if a[1][1] < 1e+50]
    #    y = [a[1][1] for a in log if a[1][1] < 1e+50]
    #    plt.plot(x, y)
    #    plt.show()

    @property
    def num_solutions(self: "Model") -> int:
        """Number of solutions found during the MIP search

        Returns:
            number of solutions stored in the solution pool

        """
        return self.solver.get_num_solutions()

    @property
    def objective_values(self: "Model") -> list[mip.Numeric]:
        """List of costs of all solutions in the solution pool

        Returns:
            costs of all solutions stored in the solution pool
            as an array from 0 (the best solution) to
            :attr:`~mip.Model.num_solutions`-1.
        """
        return [self.solver.get_objective_value_i(i) for i in range(self.num_solutions)]

    @property
    def cuts_generator(self: "Model") -> "mip.ConstrsGenerator" | None:
        """A cuts generator is an :class:`~mip.ConstrsGenerator`
        object that receives a fractional solution and tries to generate one or
        more constraints (cuts) to remove it. The cuts generator is called in
        every node of the branch-and-cut tree where a solution that violates
        the integrality constraint of one or more variables is found.

        :rtype: mip.ConstrsGenerator | None
        """

        return self.__cuts_generator

    @cuts_generator.setter
    def cuts_generator(self: "Model", cuts_generator: "mip.ConstrsGenerator" | None):
        self.__cuts_generator = cuts_generator

    @property
    def lazy_constrs_generator(
        self: "Model",
    ) -> "mip.ConstrsGenerator" | None:
        """A lazy constraints generator is an
        :class:`~mip.ConstrsGenerator` object that receives
        an integer solution and checks its feasibility. If
        the solution is not feasible then one or more constraints can be
        generated to remove it. When a lazy constraints generator is informed
        it is assumed that the initial formulation is incomplete. Thus, a
        restricted pre-processing routine may be applied. If the initial
        formulation is incomplete, it may be interesting to use the same
        :class:`~mip.ConstrsGenerator` to generate cuts *and* lazy
        constraints. The use of *only* lazy constraints may be useful then
        integer solutions rarely violate these constraints.

        :rtype: mip.ConstrsGenerator | None
        """

        return self.__lazy_constrs_generator

    @lazy_constrs_generator.setter
    def lazy_constrs_generator(
        self: "Model", lazy_constrs_generator: "mip.ConstrsGenerator" | None
    ):
        self.__lazy_constrs_generator = lazy_constrs_generator

    @property
    def emphasis(self: "Model") -> "mip.SearchEmphasis":
        """defines the main objective of the search, if set to 1 (FEASIBILITY)
        then the search process will focus on try to find quickly feasible
        solutions and improving them; if set to 2 (OPTIMALITY) then the
        search process will try to find a provable optimal solution,
        procedures to further improve the lower bounds will be activated in
        this setting, this may increase the time to produce the first
        feasible solutions but will probably pay off in longer runs;
        the default option if 0, where a balance between optimality and
        feasibility is sought.

        :rtype: mip.SearchEmphasis

        """
        return self.solver.get_emphasis()

    @emphasis.setter
    def emphasis(self: "Model", emphasis: mip.SearchEmphasis):
        self.solver.set_emphasis(emphasis)

    @property
    def preprocess(self: "Model") -> int:
        """Enables/disables pre-processing. Pre-processing tries to improve
        your MIP formulation. -1 means automatic, 0 means off and 1
        means on."""
        return self.__preprocess

    @preprocess.setter
    def preprocess(self: "Model", prep: int):
        self.__preprocess = prep

    @property
    def pump_passes(self: "Model") -> int:
        """Number of passes of the Feasibility Pump [FGL05]_ heuristic.
        You may increase this value if you are not getting feasible
        solutions."""
        return self.solver.get_pump_passes()

    @pump_passes.setter
    def pump_passes(self: "Model", passes: int):
        self.solver.set_pump_passes(passes)

    @property
    def cuts(self: "Model") -> int:
        """Controls the generation of cutting planes, -1 means automatic, 0
        disables completely, 1 (default) generates cutting planes in a moderate
        way, 2 generates cutting planes aggressively and 3 generates even more
        cutting planes. Cutting planes usually improve the LP relaxation bound
        but also make the solution time of the LP relaxation larger, so the
        overall effect is hard to predict and experimenting different values
        for this parameter may be beneficial."""

        return self.__cuts

    @cuts.setter
    def cuts(self: "Model", gencuts: int):
        self.__cuts = gencuts

    @property
    def cut_passes(self: "Model") -> int:
        """Maximum number of rounds of cutting planes. You may set this
        parameter to low values if you see that a significant amount of
        time is being spent generating cuts without any improvement in
        the lower bound. -1 means automatic, values greater than zero
        specify the maximum number of rounds."""
        return self.__cut_passes

    @cut_passes.setter
    def cut_passes(self: "Model", cp: int):
        self.__cut_passes = cp

    @property
    def clique(self: "Model") -> int:
        """Controls the generation of clique cuts. -1 means automatic,
        0 disables it, 1 enables it and 2 enables more aggressive clique
        generation."""
        return self.__clique

    @clique.setter
    def clique(self: "Model", clq: int):
        self.__clique = clq

    @property
    def start(self: "Model") -> list[tuple["mip.Var", mip.Numeric]] | None:
        """Initial feasible solution

        Enters an initial feasible solution. Only the main binary/integer
        decision variables which appear with non-zero values in the initial
        feasible solution need to be informed. Auxiliary or continuous
        variables are automatically computed.

        :rtype: list[tuple[mip.Var, mip.Numeric]] | None
        """
        return self.__start

    @start.setter
    def start(self: "Model", start: list[tuple["mip.Var", mip.Numeric]] | None):
        self.__start = start
        if start is not None:
            self.solver.set_start(start)

    def validate_mip_start(self: "Model"):
        """Validates solution entered in MIPStart

        If the solver engine printed messages indicating that the initial
        feasible solution that you entered in :attr:`~mip.Model.start` is not
        valid then you can call this method to help discovering which set of
        variables is causing infeasibility. The current version is quite
        simple: the model is relaxed and one variable entered in mipstart is
        fixed per iteration, indicating if the model still feasible or not.
        """

        logger.info("Checking feasibility of MIPStart")
        mc = self.copy()
        mc.verbose = 0
        mc.relax()
        mc.optimize()
        if mc.status == mip.OptimizationStatus.INFEASIBLE:
            logger.info("Model is infeasible.\n")
            return
        if mc.status == mip.OptimizationStatus.UNBOUNDED:
            logger.info(
                "Model is unbounded. You probably need to insert "
                "additional constraints or bounds in variables."
            )
            return
        if mc.status != mip.OptimizationStatus.OPTIMAL:
            logger.warning(
                "Unexpected status while optimizing LP relaxation:"
                " {}".format(mc.status)
            )

        logger.info("Model LP relaxation bound is {}".format(mc.objective_value))

        for var, value in self.start:
            logger.info("\tfixing %s to %g ... " % (var.name, value))
            mc += var == value
            mc.optimize()
            if mc.status == mip.OptimizationStatus.OPTIMAL:
                logger.info("ok, obj now: {}".format(mc.objective_value))
            else:
                logger.warning("NOT OK, optimization status: {}".format(mc.status))
                return

        logger.info(
            "Linear Programming relaxation of model with fixations from "
            "MIPStart is feasible."
        )
        logger.info("MIP model may still be infeasible.")

    @property
    def num_cols(self: "Model") -> int:
        """number of columns (variables) in the model"""
        return len(self.vars)

    @property
    def num_int(self: "Model") -> int:
        """number of integer variables in the model"""
        return self.solver.num_int()

    @property
    def num_rows(self: "Model") -> int:
        """number of rows (constraints) in the model"""
        return len(self.constrs)

    @property
    def num_nz(self: "Model") -> int:
        """number of non-zeros in the constraint matrix"""
        return self.solver.num_nz()

    @property
    def cutoff(self: "Model") -> mip.Numeric:
        """upper limit for the solution cost, solutions with cost > cutoff
        will be removed from the search space, a small cutoff value may
        significantly speedup the search, but if cutoff is set to a value too
        low the model will become infeasible"""
        return self.solver.get_cutoff()

    @cutoff.setter
    def cutoff(self: "Model", cutoff: float):
        self.solver.set_cutoff(cutoff)

    @property
    def integer_tol(self: "Model") -> float:
        """Maximum distance to the nearest integer for a variable to be
        considered with an integer value. Default value: 1e-6. Tightening this
        value can increase the numerical precision but also probably increase
        the running time. As floating point computations always involve some
        loss of precision, values too close to zero will likely render some
        models impossible to optimize."""
        return self.__integer_tol

    @integer_tol.setter
    def integer_tol(self: "Model", int_tol: float):
        self.__integer_tol = int_tol

    @property
    def infeas_tol(self: "Model") -> float:
        """Maximum allowed violation for constraints.

        Default value: 1e-6.  Tightening this value can increase the numerical
        precision but also probably increase the running time. As floating
        point computations always involve some loss of precision, values too
        close to zero will likely render some models impossible to optimize."""

        return self.__infeas_tol

    @infeas_tol.setter
    def infeas_tol(self: "Model", inf_tol: float):
        self.__infeas_tol = inf_tol

    @property
    def opt_tol(self: "Model") -> float:
        """Maximum reduced cost value for a solution of the LP relaxation to be
        considered optimal. Default value: 1e-6.  Tightening this value can
        increase the numerical precision but also probably increase the running
        time. As floating point computations always involve some loss of
        precision, values too close to zero will likely render some models
        impossible to optimize."""
        return self.__opt_tol

    @opt_tol.setter
    def opt_tol(self: "Model", tol: float):
        self.__opt_tol = tol

    @property
    def max_mip_gap_abs(self: "Model") -> float:
        """Tolerance for the quality of the optimal solution, if a solution
        with cost :math:`c` and a lower bound :math:`l` are available and
        :math:`c-l<` :code:`mip_gap_abs`, the search will be concluded, see
        :attr:`~mip.Model.max_mip_gap` to determine a percentage value.
        Default value: 1e-10."""
        return self.__max_mip_gap_abs

    @max_mip_gap_abs.setter
    def max_mip_gap_abs(self: "Model", max_mip_gap_abs: float):
        self.__max_mip_gap_abs = max_mip_gap_abs

    @property
    def max_mip_gap(self: "Model") -> float:
        """value indicating the tolerance for the maximum percentage deviation
        from the optimal solution cost, if a solution with cost :math:`c` and
        a lower bound :math:`l` are available and
        :math:`(c-l)/l <` :code:`max_mip_gap` the search will be concluded.
        Default value: 1e-4."""
        return self.__max_mip_gap

    @max_mip_gap.setter
    def max_mip_gap(self: "Model", max_mip_gap: float):
        self.__max_mip_gap = max_mip_gap

    @property
    def max_seconds(self: "Model") -> float:
        """time limit in seconds for search"""
        return self.solver.get_max_seconds()

    @max_seconds.setter
    def max_seconds(self: "Model", max_seconds: float):
        self.solver.set_max_seconds(max_seconds)

    @property
    def max_nodes(self: "Model") -> int:
        """maximum number of nodes to be explored in the search tree"""
        return self.solver.get_max_nodes()

    @max_nodes.setter
    def max_nodes(self: "Model", max_nodes: int):
        self.solver.set_max_nodes(max_nodes)

    @property
    def max_iter(self: "Model") -> int:
        """maximum number of simplex iterations for LP solves (default: no limit)"""
        return self.solver.get_max_iter()

    @max_iter.setter
    def max_iter(self: "Model", max_iter: int):
        self.solver.set_max_iter(max_iter)

    @property
    def max_solutions(self: "Model") -> int:
        """solution limit, search will be stopped when :code:`max_solutions`
        were found"""
        return self.solver.get_max_solutions()

    @max_solutions.setter
    def max_solutions(self: "Model", max_solutions: int):
        self.solver.set_max_solutions(max_solutions)

    @property
    def seed(self: "Model") -> int:
        """Random seed. Small changes in the first decisions while solving the LP
        relaxation and the MIP can have a large impact in the performance,
        as discussed in [Fisch14]_. This behaviour can be exploited with multiple
        independent runs with different random seeds."""

        return self.__seed

    @seed.setter
    def seed(self: "Model", seed: int):
        self.__seed = seed

    @property
    def round_int_vars(self: "Model") -> bool:
        """MIP solvers perform computations using *limited precision* arithmetic.
        Thus a variable with value 0 may appear in the solution as
        0.000000000001. Thus, comparing this var to zero would return false.
        The safest approach would be to use something like abs(v.x) < 1e-7.
        To simplify code the solution value of integer variables can be
        automatically rounded to the nearest integer and then, comparisons like
        v.x == 0 would work. Rounding is not always a good idea specially in
        models with numerical instability, since it can increase the
        infeasibilities."""

        return self.__round_int_vars

    @round_int_vars.setter
    def round_int_vars(self: "Model", round_iv: bool):
        self.__round_int_vars = round_iv

    @property
    def sol_pool_size(self: "Model") -> int:

        """Maximum number of solutions that will be stored during the search.
        To check how many solutions were found during the search use
        :meth:`~mip.Model.num_solutions`."""

        return self.__sol_pool_size

    @sol_pool_size.setter
    def sol_pool_size(self: "Model", sol_pool_size: int):
        if sol_pool_size < 1:
            raise ValueError("Pool size must be at least one.")
        self.__sol_pool_size = sol_pool_size

    @property
    def status(self: "Model") -> mip.OptimizationStatus:
        """optimization status, which can be OPTIMAL(0), ERROR(-1),
        INFEASIBLE(1), UNBOUNDED(2). When optimizing problems
        with integer variables some additional cases may happen, FEASIBLE(3)
        for the case when a feasible solution was found but optimality was
        not proved, INT_INFEASIBLE(4) for the case when the lp relaxation is
        feasible but no feasible integer solution exists and
        NO_SOLUTION_FOUND(5) for the case when an integer solution was not
        found in the optimization.

        :rtype: mip.OptimizationStatus
        """
        return self._status

    def add_cut(self: "Model", cut: "mip.LinExpr"):

        """Adds a violated inequality (cutting plane) to the linear programming
        model. If called outside the cut callback performs exactly as
        :meth:`~mip.Model.add_constr`. When called inside the cut
        callback the cut is included in the solver's cut pool, which will later
        decide if this cut should be added or not to the model. Repeated cuts,
        or cuts which will probably be less effective, e.g. with a very small
        violation, can be discarded.

        Args:
            cut(mip.LinExpr): violated inequality
        """
        self.solver.add_cut(cut)

    def remove(
        self: "Model",
        objects: mip.Var | mip.Constr | list["mip.Var" | "mip.Constr"],
    ):
        """removes variable(s) and/or constraint(s) from the model

        Args:
            objects (mip.Var | mip.Constr | list[mip.Var | mip.Constr]):
                can be a :class:`~mip.Var`, a :class:`~mip.Constr` or a list of these objects
        """
        if isinstance(objects, (mip.Var, mip.Constr)):
            objects = [objects]

        if isinstance(objects, list):
            vlist = []
            clist = []
            for o in objects:
                if isinstance(o, mip.Var):
                    vlist.append(o)
                elif isinstance(o, mip.Constr):
                    clist.append(o)
                else:
                    raise TypeError(
                        "Cannot handle removal of object of type "
                        "{} from model".format(type(o))
                    )
            if vlist:
                self.vars.remove(vlist)
            if clist:
                self.constrs.remove(clist)
        else:
            raise TypeError(
                "Cannot handle removal of object of type "
                "{} from model".format(type(objects))
            )

    def translate(self: "Model", ref) -> list[Any] | dict[Any, Any] | "mip.Var":
        """Translates references of variables/containers of variables
        from another model to this model. Can be used to translate
        references of variables in the original model to references
        of variables in the pre-processed model.

        :rtype: list[Any] | dict[Any, Any] | mip.Var
        """

        res = None  # type: list[Any] | dict[Any, Any] | Var

        if isinstance(ref, mip.Var):
            return self.var_by_name(ref.name)
        if isinstance(ref, list):
            res = list()
            for el in ref:
                res.append(self.translate(el))
            return res
        if isinstance(ref, dict):
            res = dict()
            for key, value in ref.items():
                res[key] = self.translate(value)
            return res

        return ref

    def check_optimization_results(self):
        """Checks the consistency of the optimization results, i.e., if the
        solution(s) produced by the MIP solver respect all constraints and
        variable values are within acceptable bounds and are integral when
        requested."""
        if self.status in [
            mip.OptimizationStatus.FEASIBLE,
            mip.OptimizationStatus.OPTIMAL,
        ]:
            assert self.num_solutions >= 1
        if self.num_solutions or self.status in [
            mip.OptimizationStatus.FEASIBLE,
            mip.OptimizationStatus.OPTIMAL,
        ]:
            if self.sense == mip.MINIMIZE:
                assert self.objective_bound <= self.objective_value + 1e-10
            else:
                assert self.objective_bound + 1e-10 >= self.objective_value

            for c in self.constrs:
                if c.expr.violation >= self.infeas_tol + self.infeas_tol * 0.1:
                    raise mip.InfeasibleSolution(
                        "Constraint {}:\n{}\n is violated."
                        "Computed violation is {}."
                        "Tolerance for infeasibility is {}."
                        "Solution status is {}.".format(
                            c.name,
                            str(c),
                            c.expr.violation,
                            self.infeas_tol,
                            self.status,
                        )
                    )
            for v in self.vars:
                if (
                    v.x <= v.lb - self.infeas_tol - 1e-20
                    or v.x >= v.ub + self.infeas_tol + 1e-20
                ):
                    raise mip.InfeasibleSolution(
                        "Invalid solution value for "
                        "variable {}={} variable bounds"
                        " are [{}, {}].".format(v.name, v.x, v.lb, v.ub)
                    )
                if v.var_type in [mip.BINARY, mip.INTEGER]:
                    if (round(v.x) - v.x) >= self.integer_tol + self.integer_tol * 0.1:
                        raise mip.InfeasibleSolution(
                            "Variable {}={} should be integral.".format(v.name, v.x)
                        )

    def reset(self):
        """Discards the current solution, putting the model to an unsolved state."""
        self.solver.reset()
        self._status = mip.OptimizationStatus.LOADED
        self.__gap = mip.INF
        self.__plog = mip.ProgressLog()


def maximize(objective: "mip.LinExpr" | "mip.Var") -> "mip.LinExpr":
    """
    Function that should be used to set the objective function to MAXIMIZE
    a given linear expression (passed as argument).

    Args:
        objective(mip.LinExpr | Var): linear expression

    :rtype: mip.LinExpr
    """
    if isinstance(objective, mip.Var):
        objective = mip.LinExpr([objective], [1.0])
    objective.sense = mip.MAXIMIZE
    return objective


def minimize(objective: "mip.LinExpr" | "mip.Var") -> "mip.LinExpr":
    """
    Function that should be used to set the objective function to MINIMIZE
    a given linear expression (passed as argument).

    Args:
        objective(mip.LinExpr | Var): linear expression

    :rtype: mip.LinExpr
    """
    if isinstance(objective, mip.Var):
        objective = mip.LinExpr([objective], [1.0])
    objective.sense = mip.MINIMIZE
    return objective


def xsum(terms) -> "mip.LinExpr":
    """
    Function that should be used to create a linear expression from a
    summation. While the python function sum() can also be used, this
    function is optimized version for quickly generating the linear
    expression.

    Args:
        terms: set (ideally a list) of terms to be summed

    :rtype: mip.LinExpr
    """
    result = mip.LinExpr()
    for term in terms:
        if isinstance(term, mip.Var):
            result.add_var(term)
        else:
            result.add_term(term)
    return result


def compute_features(model: "Model") -> list[float]:
    """This function computes instance features for a MIP. Features are
    instance characteristics, such as number of columns, rows, matrix density,
    etc. These features can be used in machine learning algorithms to recommend
    parameter settings. To check names of features that are computed in this
    vector use :py:meth:`~mip.features`

    Arguments:
        model(Model): the MIP model were features will be extracted
    """
    return model.solver.feature_values()


def features() -> list[str]:
    """This function returns the list of problem feature names that can be
    computed :py:meth:`~mip.compute_features`
    """
    import mip.cbc

    return mip.cbc.feature_names()


# function aliases
quicksum = xsum


def save_mipstart(sol: list[tuple["mip.Var", mip.Numeric]], file_name: str, obj=0.0):
    """Saves a solution in a MIPStart (MST) file."""
    f = open(file_name, "w")
    f.write("Feasible solution - objective {}\n".format(obj))
    for i, (var, val) in enumerate(sol):
        f.write("{} {} {} {}\n".format(i, var.name, val, var.obj))
    f.close()


def load_mipstart(file_name: str) -> list[tuple[str, mip.Numeric]]:
    """Loads a MIPStart (MST) file."""
    f = open(file_name)
    result = []
    next(f)
    for line in f:
        line = line.rstrip().lstrip()
        line = " ".join(line.split())
        lc = line.split(" ")
        result.append((lc[1], float(lc[2])))
    return result


def read_custom_settings():
    global customCbcLib
    from pathlib import Path

    home = str(Path.home())
    import os

    config_path = os.path.join(home, ".config")
    if os.path.isdir(config_path):
        config_file = os.path.join(config_path, "python-mip")
        if os.path.isfile(config_file):
            f = open(config_file, "r")
            for line in f:
                if "=" in line:
                    cols = line.split("=")
                    if cols[0].strip().lower() == "cbc-library":
                        customCbcLib = cols[1].lstrip().rstrip().replace('"', "")


logger.info("Using Python-MIP package version {}".format(__version__))
customCbcLib = ""
read_custom_settings()

# vim: ts=4 sw=4 et
