"""
High-level functions and classes for solving a wide variety of economic models.
The "core" of HARK is a framework for "microeconomic" and "macroeconomic"
models.  A micro model concerns the dynamic optimization problem for some type
of agents, where agents take the inputs to their problem as exogenous.  A macro
model adds an additional layer, endogenizing some of the inputs to the micro
problem by finding a general equilibrium dynamic rule.
"""

# Import basic modules
import inspect
import sys
from collections import namedtuple
from copy import copy, deepcopy
from dataclasses import dataclass, field
from numbers import Real
from time import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple, Union
from warnings import warn
import multiprocessing
from joblib import Parallel, delayed
from pandas import DataFrame

import numpy as np
import pandas as pd
from xarray import DataArray

from HARK.distributions import (
    Distribution,
    IndexDistribution,
    combine_indep_dstns,
)
from HARK.utilities import NullFunc, get_arg_names, get_it_from
from HARK.simulator import make_simulator_from_agent
from HARK.SSJutils import (
    has_newborn_cohorts,
    make_basic_SSJ_matrices,
    make_flat_LC_SSJ_matrices,
    calc_shock_response_manually,
)
from HARK.metric import MetricObject, distance_metric

__all__ = [
    "AgentType",
    "Market",
    "Parameters",
    "Model",
    "AgentPopulation",
    "multi_thread_commands",
    "multi_thread_commands_fake",
    "NullFunc",
    "make_one_period_oo_solver",
    "distribute_params",
]


class Parameters:
    """
    A smart container for model parameters that handles age-varying dynamics.

    This class stores parameters as an internal dictionary and manages their
    age-varying properties, providing both attribute-style and dictionary-style
    access. It is designed to handle the time-varying dynamics of parameters
    in economic models.

    Attributes
    ----------
    _length : int
        The terminal age of the agents in the model.
    _invariant_params : Set[str]
        A set of parameter names that are invariant over time.
    _varying_params : Set[str]
        A set of parameter names that vary over time.
    _parameters : Dict[str, Any]
        The internal dictionary storing all parameters.
    """

    __slots__ = (
        "_length",
        "_invariant_params",
        "_varying_params",
        "_parameters",
        "_frozen",
        "_namedtuple_cache",
    )

    def __init__(self, **parameters: Any) -> None:
        """
        Initialize a Parameters object and parse the age-varying dynamics of parameters.

        Parameters
        ----------
        T_cycle : int, optional
            The number of time periods in the model cycle (default: 1).
            Must be >= 1.
        frozen : bool, optional
            If True, the Parameters object will be immutable after initialization
            (default: False).
        _time_inv : List[str], optional
            List of parameter names to explicitly mark as time-invariant,
            overriding automatic inference.
        _time_vary : List[str], optional
            List of parameter names to explicitly mark as time-varying,
            overriding automatic inference.
        **parameters : Any
            Any number of parameters in the form key=value.

        Raises
        ------
        ValueError
            If T_cycle is less than 1.

        Notes
        -----
        Automatic time-variance inference rules:
        - Scalars (int, float, bool, None) are time-invariant
        - NumPy arrays are time-invariant (use lists/tuples for time-varying)
        - Single-element lists/tuples [x] are unwrapped to x and time-invariant
        - Multi-element lists/tuples are time-varying if length matches T_cycle
        - 2D arrays with first dimension matching T_cycle are time-varying
        - Distributions and Callables are time-invariant

        Use _time_inv or _time_vary to override automatic inference when needed.
        """
        # Extract special parameters
        self._length: int = parameters.pop("T_cycle", 1)
        frozen: bool = parameters.pop("frozen", False)
        time_inv_override: List[str] = parameters.pop("_time_inv", [])
        time_vary_override: List[str] = parameters.pop("_time_vary", [])

        # Validate T_cycle
        if self._length < 1:
            raise ValueError(f"T_cycle must be >= 1, got {self._length}")

        # Initialize internal state
        self._invariant_params: Set[str] = set()
        self._varying_params: Set[str] = set()
        self._parameters: Dict[str, Any] = {"T_cycle": self._length}
        self._frozen: bool = False  # Set to False initially to allow setup
        self._namedtuple_cache: Optional[type] = None

        # Set parameters using automatic inference
        for key, value in parameters.items():
            self[key] = value

        # Apply explicit overrides
        for param in time_inv_override:
            if param in self._parameters:
                self._mark_invariant(param)

        for param in time_vary_override:
            if param in self._parameters:
                self._mark_varying(param)

        # Freeze if requested
        self._frozen = frozen

    def _mark_invariant(self, key: str) -> None:
        """Tag ``key`` as time-invariant; ensure it is not also marked varying."""
        self._invariant_params.add(key)
        self._varying_params.discard(key)

    def _mark_varying(self, key: str) -> None:
        """Tag ``key`` as time-varying; ensure it is not also marked invariant."""
        self._varying_params.add(key)
        self._invariant_params.discard(key)

    def __getitem__(self, item_or_key: Union[int, str]) -> Union["Parameters", Any]:
        """
        Access parameters by age index or parameter name.

        If item_or_key is an integer, returns a Parameters object with the parameters
        that apply to that age. This includes all invariant parameters and the
        `item_or_key`th element of all age-varying parameters. If item_or_key is a
        string, it returns the value of the parameter with that name.

        Parameters
        ----------
        item_or_key : Union[int, str]
            Age index or parameter name.

        Returns
        -------
        Union[Parameters, Any]
            A new Parameters object for the specified age, or the value of the
            specified parameter.

        Raises
        ------
        ValueError:
            If the age index is out of bounds.
        KeyError:
            If the parameter name is not found.
        TypeError:
            If the key is neither an integer nor a string.
        """
        if isinstance(item_or_key, int):
            if item_or_key < 0 or item_or_key >= self._length:
                raise ValueError(
                    f"Age {item_or_key} is out of bounds (valid: 0-{self._length - 1})."
                )

            params = {key: self._parameters[key] for key in self._invariant_params}
            params.update(
                {
                    key: (
                        self._parameters[key][item_or_key]
                        if isinstance(self._parameters[key], (list, tuple, np.ndarray))
                        else self._parameters[key]
                    )
                    for key in self._varying_params
                }
            )
            return Parameters(**params)
        elif isinstance(item_or_key, str):
            return self._parameters[item_or_key]
        else:
            raise TypeError("Key must be an integer (age) or string (parameter name).")

    def __setitem__(self, key: str, value: Any) -> None:
        """
        Set parameter values, automatically inferring time variance.

        If the parameter is a scalar, numpy array, boolean, distribution, callable
        or None, it is assumed to be invariant over time. If the parameter is a
        list or tuple, it is assumed to be varying over time. If the parameter
        is a list or tuple of length greater than 1, the length of the list or
        tuple must match the `_length` attribute of the Parameters object.

        2D numpy arrays with first dimension matching T_cycle are treated as
        time-varying parameters.

        Parameters
        ----------
        key : str
            Name of the parameter.
        value : Any
            Value of the parameter.

        Raises
        ------
        ValueError:
            If the parameter name is not a string or if the value type is unsupported.
            If the parameter value is inconsistent with the current model length.
        RuntimeError:
            If the Parameters object is frozen.
        """
        if self._frozen:
            raise RuntimeError("Cannot modify frozen Parameters object")

        if not isinstance(key, str):
            raise ValueError(f"Parameter name must be a string, got {type(key)}")

        # Check for 2D numpy arrays with time-varying first dimension
        if isinstance(value, np.ndarray) and value.ndim >= 2:
            if value.shape[0] == self._length:
                self._mark_varying(key)
            else:
                self._mark_invariant(key)
        elif isinstance(
            value,
            (
                int,
                float,
                np.ndarray,
                type(None),
                Distribution,
                bool,
                Callable,
                MetricObject,
            ),
        ):
            self._mark_invariant(key)
        elif isinstance(value, (list, tuple)):
            if len(value) == 1:
                value = value[0]
                self._mark_invariant(key)
            elif self._length is None or self._length == 1:
                self._length = len(value)
                self._mark_varying(key)
            elif len(value) == self._length:
                self._mark_varying(key)
            else:
                raise ValueError(
                    f"Parameter {key} must have length 1 or {self._length}, not {len(value)}"
                )
        else:
            raise ValueError(f"Unsupported type for parameter {key}: {type(value)}")

        self._parameters[key] = value

    def __iter__(self) -> Iterator[str]:
        """Allow iteration over parameter names."""
        return iter(self._parameters)

    def __len__(self) -> int:
        """Return the number of parameters."""
        return len(self._parameters)

    def keys(self) -> Iterator[str]:
        """Return a view of parameter names."""
        return self._parameters.keys()

    def values(self) -> Iterator[Any]:
        """Return a view of parameter values."""
        return self._parameters.values()

    def items(self) -> Iterator[Tuple[str, Any]]:
        """Return a view of parameter (name, value) pairs."""
        return self._parameters.items()

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert parameters to a plain dictionary.

        Returns
        -------
        Dict[str, Any]
            A dictionary containing all parameters.
        """
        return dict(self._parameters)

    def to_namedtuple(self) -> namedtuple:
        """
        Convert parameters to a namedtuple.

        The namedtuple class is cached for efficiency on repeated calls.

        Returns
        -------
        namedtuple
            A namedtuple containing all parameters.
        """
        if self._namedtuple_cache is None:
            self._namedtuple_cache = namedtuple("Parameters", self.keys())
        return self._namedtuple_cache(**self.to_dict())

    def update(self, other: Union["Parameters", Dict[str, Any]]) -> None:
        """
        Update parameters from another Parameters object or dictionary.

        Parameters
        ----------
        other : Union[Parameters, Dict[str, Any]]
            The source of parameters to update from.

        Raises
        ------
        TypeError
            If the input is neither a Parameters object nor a dictionary.
        """
        if isinstance(other, Parameters):
            for key, value in other._parameters.items():
                self[key] = value
        elif isinstance(other, dict):
            for key, value in other.items():
                self[key] = value
        else:
            raise TypeError(
                "Update source must be a Parameters object or a dictionary."
            )

    def __repr__(self) -> str:
        """Return a detailed string representation of the Parameters object."""
        return (
            f"Parameters(_length={self._length}, "
            f"_invariant_params={self._invariant_params}, "
            f"_varying_params={self._varying_params}, "
            f"_parameters={self._parameters})"
        )

    def __str__(self) -> str:
        """Return a simple string representation of the Parameters object."""
        return f"Parameters({str(self._parameters)})"

    def __getattr__(self, name: str) -> Any:
        """
        Allow attribute-style access to parameters.

        Parameters
        ----------
        name : str
            Name of the parameter to access.

        Returns
        -------
        Any
            The value of the specified parameter.

        Raises
        ------
        AttributeError:
            If the parameter name is not found.
        """
        if name.startswith("_"):
            return super().__getattribute__(name)
        try:
            return self._parameters[name]
        except KeyError:
            raise AttributeError(f"'Parameters' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        """
        Allow attribute-style setting of parameters.

        Parameters
        ----------
        name : str
            Name of the parameter to set.
        value : Any
            Value to set for the parameter.
        """
        if name.startswith("_"):
            super().__setattr__(name, value)
        else:
            self[name] = value

    def __contains__(self, item: str) -> bool:
        """Check if a parameter exists in the Parameters object."""
        return item in self._parameters

    def copy(self) -> "Parameters":
        """
        Create a deep copy of the Parameters object.

        Returns
        -------
        Parameters
            A new Parameters object with the same contents.
        """
        return deepcopy(self)

    def add_to_time_vary(self, *params: str) -> None:
        """
        Adds any number of parameters to the time-varying set.

        Parameters
        ----------
        *params : str
            Any number of strings naming parameters to be added to time_vary.
        """
        for param in params:
            if param in self._parameters:
                self._mark_varying(param)
            else:
                warn(
                    f"Parameter '{param}' does not exist and cannot be added to time_vary."
                )

    def add_to_time_inv(self, *params: str) -> None:
        """
        Adds any number of parameters to the time-invariant set.

        Parameters
        ----------
        *params : str
            Any number of strings naming parameters to be added to time_inv.
        """
        for param in params:
            if param in self._parameters:
                self._mark_invariant(param)
            else:
                warn(
                    f"Parameter '{param}' does not exist and cannot be added to time_inv."
                )

    def del_from_time_vary(self, *params: str) -> None:
        """
        Removes any number of parameters from the time-varying set.

        Parameters
        ----------
        *params : str
            Any number of strings naming parameters to be removed from time_vary.
        """
        for param in params:
            self._varying_params.discard(param)

    def del_from_time_inv(self, *params: str) -> None:
        """
        Removes any number of parameters from the time-invariant set.

        Parameters
        ----------
        *params : str
            Any number of strings naming parameters to be removed from time_inv.
        """
        for param in params:
            self._invariant_params.discard(param)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a parameter value, returning a default if not found.

        Parameters
        ----------
        key : str
            The parameter name.
        default : Any, optional
            The default value to return if the key is not found.

        Returns
        -------
        Any
            The parameter value or the default.
        """
        return self._parameters.get(key, default)

    def set_many(self, **kwargs: Any) -> None:
        """
        Set multiple parameters at once.

        Parameters
        ----------
        **kwargs : Keyword arguments representing parameter names and values.
        """
        for key, value in kwargs.items():
            self[key] = value

    def is_time_varying(self, key: str) -> bool:
        """
        Check if a parameter is time-varying.

        Parameters
        ----------
        key : str
            The parameter name.

        Returns
        -------
        bool
            True if the parameter is time-varying, False otherwise.
        """
        return key in self._varying_params

    def at_age(self, age: int) -> "Parameters":
        """
        Get parameters for a specific age.

        This is an alternative to integer indexing (params[age]) that is more
        explicit and avoids potential confusion with dictionary-style access.

        Parameters
        ----------
        age : int
            The age index to retrieve parameters for.

        Returns
        -------
        Parameters
            A new Parameters object with parameters for the specified age.

        Raises
        ------
        ValueError
            If the age index is out of bounds.

        Examples
        --------
        >>> params = Parameters(T_cycle=3, beta=[0.95, 0.96, 0.97], sigma=2.0)
        >>> age_1_params = params.at_age(1)
        >>> age_1_params.beta
        0.96
        """
        return self[age]

    def validate(self) -> None:
        """
        Validate parameter consistency.

        Checks that all time-varying parameters have length matching T_cycle.
        This is useful after manual modifications or when parameters are set
        programmatically.

        Raises
        ------
        ValueError
            If any time-varying parameter has incorrect length.

        Examples
        --------
        >>> params = Parameters(T_cycle=3, beta=[0.95, 0.96, 0.97])
        >>> params.validate()  # Passes
        >>> params.add_to_time_vary("beta")
        >>> params.validate()  # Still passes
        """
        errors = []
        for param in self._varying_params:
            value = self._parameters[param]
            if isinstance(value, (list, tuple)):
                if len(value) != self._length:
                    errors.append(
                        f"Parameter '{param}' has length {len(value)}, expected {self._length}"
                    )
            elif isinstance(value, np.ndarray):
                if value.ndim == 0:
                    errors.append(
                        f"Parameter '{param}' is a 0-dimensional array (scalar), "
                        "which should not be time-varying"
                    )
                elif value.ndim >= 2:
                    if value.shape[0] != self._length:
                        errors.append(
                            f"Parameter '{param}' has first dimension {value.shape[0]}, expected {self._length}"
                        )
                elif value.ndim == 1:
                    if len(value) != self._length:
                        errors.append(
                            f"Parameter '{param}' has length {len(value)}, expected {self._length}"
                        )
                elif value.ndim == 0:
                    errors.append(
                        f"Parameter '{param}' is a 0-dimensional numpy array, expected length {self._length}"
                    )

        if errors:
            raise ValueError(
                "Parameter validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            )


class Model:
    """
    A class with special handling of parameters assignment.
    """

    def __init__(self):
        if not hasattr(self, "parameters"):
            self.parameters = {}
        if not hasattr(self, "constructors"):
            self.constructors = {}

    def assign_parameters(self, **kwds):
        """
        Assign an arbitrary number of attributes to this agent.

        Parameters
        ----------
        **kwds : keyword arguments
            Any number of keyword arguments of the form key=value.
            Each value will be assigned to the attribute named in self.

        Returns
        -------
            None
        """
        self.parameters.update(kwds)
        for key in kwds:
            setattr(self, key, kwds[key])

    def get_parameter(self, name):
        """
        Returns a parameter of this model

        Parameters
        ----------
        name : str
            The name of the parameter to get

        Returns
        -------
        value : The value of the parameter
        """
        return self.parameters[name]

    def __eq__(self, other):
        if isinstance(other, type(self)):
            return self.parameters == other.parameters

        return NotImplemented

    def __str__(self):
        type_ = type(self)
        module = type_.__module__
        qualname = type_.__qualname__

        s = f"<{module}.{qualname} object at {hex(id(self))}.\n"
        s += "Parameters:"

        for p in self.parameters:
            s += f"\n{p}: {self.parameters[p]}"

        s += ">"
        return s

    def describe(self):
        return self.__str__()

    def del_param(self, param_name):
        """
        Deletes a parameter from this instance, removing it both from the object's
        namespace (if it's there) and the parameters dictionary (likewise).

        Parameters
        ----------
        param_name : str
            A string naming a parameter or data to be deleted from this instance.
            Removes information from self.parameters dictionary and own namespace.

        Returns
        -------
        None
        """
        if param_name in self.parameters:
            del self.parameters[param_name]
        if hasattr(self, param_name):
            delattr(self, param_name)

    def _gather_constructor_args(self, key, constructor):
        """
        Gather all arguments needed to call the given constructor.

        Handles both the special ``get_it_from`` case and normal callables.
        For a normal callable the method inspects the function signature to
        find every required argument, then resolves each argument from the
        instance namespace (``self.<arg>``) or from ``self.parameters``.
        Arguments that have a default value are silently skipped when they
        cannot be found; required arguments that cannot be resolved are
        recorded as missing.

        Parameters
        ----------
        key : str
            The name of the constructed object (used to record missing pairs).
        constructor : callable or get_it_from
            The constructor to be called.

        Returns
        -------
        temp_dict : dict
            Keyword arguments to pass to the constructor.
        any_missing : bool
            True when at least one required argument could not be resolved.
        missing_args : list of str
            Names of unresolved required arguments.
        missing_key_data : list of tuple
            ``(key, arg)`` pairs for every unresolved required argument.
        """
        missing_key_data = []

        # SPECIAL: if the constructor is get_it_from, handle it separately
        if isinstance(constructor, get_it_from):
            try:
                parent = getattr(self, constructor.name)
                query = key
                any_missing = False
                missing_args = []
            except AttributeError:
                parent = None
                query = None
                any_missing = True
                missing_args = [constructor.name]
            temp_dict = {"parent": parent, "query": query}
            return temp_dict, any_missing, missing_args, missing_key_data

        # Normal constructor: inspect signature and gather arguments
        args_needed = get_arg_names(constructor)
        has_no_default = {
            k: v.default is inspect.Parameter.empty
            for k, v in inspect.signature(constructor).parameters.items()
        }
        temp_dict = {}
        any_missing = False
        missing_args = []
        for this_arg in args_needed:
            if hasattr(self, this_arg):
                temp_dict[this_arg] = getattr(self, this_arg)
            else:
                try:
                    temp_dict[this_arg] = self.parameters[this_arg]
                except KeyError:
                    if has_no_default[this_arg]:
                        # Record missing key-data pair
                        any_missing = True
                        missing_key_data.append((key, this_arg))
                        missing_args.append(this_arg)

        return temp_dict, any_missing, missing_args, missing_key_data

    def _attempt_construct(self, key, i, keys_complete, backup, errors, force):
        """
        Attempt to construct the object for a single key.

        The method looks up the constructor, gathers its arguments, runs it,
        and records any errors.  It also handles the ``None``-constructor case
        (restore from backup) and the missing-args case (record and defer).

        Parameters
        ----------
        key : str
            The name of the object to construct.
        i : int
            Index of *key* inside the ``keys`` array (used to update
            ``keys_complete``).
        keys_complete : np.ndarray of bool
            Boolean array indicating which keys have been completed; mutated
            in place when this key succeeds.
        backup : dict
            Dictionary of pre-construction attribute values.
        errors : dict
            ``self._constructor_errors``; mutated in place.
        force : bool
            When True, swallow exceptions and continue; when False, re-raise.

        Returns
        -------
        accomplished : bool
            True when the key was completed (constructor ran or was None).
        missing_key_data : list of tuple
            ``(key, arg)`` pairs recorded for missing required arguments.
        """
        missing_key_data = []

        # Look up the constructor for this key
        try:
            constructor = self.constructors[key]
        except Exception as not_found:
            errors[key] = "No constructor found for " + str(not_found)
            if force:
                return False, missing_key_data
            else:
                raise KeyError("No constructor found for " + key) from None

        # If the constructor is None, restore from backup and mark complete
        if constructor is None:
            if key in backup.keys():
                setattr(self, key, backup[key])
                self.parameters[key] = backup[key]
            keys_complete[i] = True
            return True, missing_key_data

        # Gather arguments for the constructor
        temp_dict, any_missing, missing_args, missing_key_data = (
            self._gather_constructor_args(key, constructor)
        )

        # If all required data was found, run the constructor and store the result
        if not any_missing:
            try:
                temp = constructor(**temp_dict)
            except Exception as problem:
                errors[key] = str(type(problem)) + ": " + str(problem)
                self.del_param(key)
                if force:
                    return False, missing_key_data
                else:
                    raise
            setattr(self, key, temp)
            self.parameters[key] = temp
            if key in errors:
                del errors[key]
            keys_complete[i] = True
            return True, missing_key_data

        # Some required arguments were missing; record and defer
        msg = "Missing required arguments: " + ", ".join(missing_args)
        errors[key] = msg
        self.del_param(key)
        # Never raise exceptions here, as the arguments might be filled in later
        return False, missing_key_data

    def _construct_pass(self, keys, keys_complete, backup, errors, force):
        """
        Perform one full sweep over all incomplete keys.

        Calls ``_attempt_construct`` for every key that has not yet been
        completed and accumulates results.

        Parameters
        ----------
        keys : sequence of str
            All keys requested for construction.
        keys_complete : np.ndarray of bool
            Boolean array indicating which keys have been completed; mutated
            in place by ``_attempt_construct``.
        backup : dict
            Dictionary of pre-construction attribute values.
        errors : dict
            ``self._constructor_errors``; mutated in place.
        force : bool
            Passed through to ``_attempt_construct``.

        Returns
        -------
        anything_accomplished : bool
            True when at least one key was completed during this pass.
        missing_key_data : list of tuple
            Accumulated ``(key, arg)`` pairs for all unresolved required
            arguments across every incomplete key.
        """
        anything_accomplished = False
        missing_key_data = []

        for i, key in enumerate(keys):
            if keys_complete[i]:
                continue  # This key has already been built

            accomplished, key_missing = self._attempt_construct(
                key, i, keys_complete, backup, errors, force
            )
            if accomplished:
                anything_accomplished = True
            missing_key_data.extend(key_missing)

        return anything_accomplished, missing_key_data

    def construct(self, *args, force=False):
        """
        Top-level method for building constructed inputs. If called without any
        inputs, construct builds each of the objects named in the keys of the
        constructors dictionary; it draws inputs for the constructors from the
        parameters dictionary and adds its results to the same. If passed one or
        more strings as arguments, the method builds only the named keys. The
        method will do multiple "passes" over the requested keys, as some cons-
        tructors require inputs built by other constructors. If any requested
        constructors failed to build due to missing data, those keys (and the
        missing data) will be named in self._missing_key_data. Other errors are
        recorded in the dictionary attribute _constructor_errors.

        This method tries to "start from scratch" by removing prior constructed
        objects, holding them in a backup dictionary during construction. This
        is done so that dependencies among constructors are resolved properly,
        without mistakenly relying on "old information". A backup value is used
        if a constructor function is set to None (i.e. "don't do anything"), or
        if the construct method fails to produce a new object.

        Parameters
        ----------
        *args : str, optional
            Keys of self.constructors that are requested to be constructed.
            If no arguments are passed, *all* elements of the dictionary are implied.
        force : bool, optional
            When True, the method will force its way past any errors, including
            missing constructors, missing arguments for constructors, and errors
            raised during execution of constructors. Information about all such
            errors is stored in the dictionary attributes described above. When
            False (default), any errors or exception will be raised.

        Returns
        -------
        None
        """
        # Set up the requested work
        if len(args) > 0:
            keys = args
        else:
            keys = list(self.constructors.keys())
        N_keys = len(keys)
        keys_complete = np.zeros(N_keys, dtype=bool)
        if N_keys == 0:
            return  # Do nothing if there are no constructed objects

        # Remove pre-existing constructed objects, preventing "incomplete" updates,
        # but store the current values in a backup dictionary in case something fails
        backup = {}
        for key in keys:
            if hasattr(self, key):
                backup[key] = getattr(self, key)
                self.del_param(key)

        # Get the dictionary of constructor errors
        if not hasattr(self, "_constructor_errors"):
            self._constructor_errors = {}
        errors = self._constructor_errors

        # As long as the work isn't complete and we made some progress on the last
        # pass, repeatedly perform passes of trying to construct objects
        any_keys_incomplete = np.any(np.logical_not(keys_complete))
        go = any_keys_incomplete
        while go:
            anything_accomplished, missing_key_data = self._construct_pass(
                keys, keys_complete, backup, errors, force
            )
            any_keys_incomplete = np.any(np.logical_not(keys_complete))
            go = any_keys_incomplete and anything_accomplished

        # Store missing key-data pairs and exit
        self._missing_key_data = missing_key_data
        self._constructor_errors = errors
        if any_keys_incomplete:
            msg = "Did not construct these objects:"
            for i in range(N_keys):
                if keys_complete[i]:
                    continue
                msg += " " + keys[i] + ","
                key = keys[i]
                if key in backup.keys():
                    setattr(self, key, backup[key])
                    self.parameters[key] = backup[key]
            msg = msg[:-1]
            if not force:
                raise ValueError(msg)
        return

    def describe_constructors(self, *args):
        """
        Prints to screen a string describing this instance's constructed objects,
        including their names, the function that constructs them, the names of
        those functions inputs, and whether those inputs are present.

        Parameters
        ----------
        *args : str, optional
            Optional list of strings naming constructed inputs to be described.
            If none are passed, all constructors are described.

        Returns
        -------
        None
        """
        if len(args) > 0:
            keys = args
        else:
            keys = list(self.constructors.keys())
        yes = "\u2713"
        no = "X"
        maybe = "*"
        noyes = [no, yes]

        out = ""
        for key in keys:
            has_val = hasattr(self, key) or (key in self.parameters)

            try:
                constructor = self.constructors[key]
            except KeyError:
                out += noyes[int(has_val)] + " " + key + " : NO CONSTRUCTOR FOUND\n"
                continue

            # Get the constructor function if possible
            if isinstance(constructor, get_it_from):
                parent_name = self.constructors[key].name
                out += (
                    noyes[int(has_val)]
                    + " "
                    + key
                    + " : get it from "
                    + parent_name
                    + "\n"
                )
                continue
            else:
                out += (
                    noyes[int(has_val)]
                    + " "
                    + key
                    + " : "
                    + constructor.__name__
                    + "\n"
                )

            # Get constructor argument names
            arg_names = get_arg_names(constructor)
            has_no_default = {
                k: v.default is inspect.Parameter.empty
                for k, v in inspect.signature(constructor).parameters.items()
            }

            # Check whether each argument exists
            for j in range(len(arg_names)):
                this_arg = arg_names[j]
                if hasattr(self, this_arg) or this_arg in self.parameters:
                    symb = yes
                elif not has_no_default[this_arg]:
                    symb = maybe
                else:
                    symb = no
                out += "    " + symb + " " + this_arg + "\n"

        # Print the string to screen
        print(out)
        return

    # This is a "synonym" method so that old calls to update() still work
    def update(self, *args, **kwargs):
        self.construct(*args, **kwargs)


class AgentType(Model):
    """
    A superclass for economic agents in the HARK framework. Each model should
    specify its own subclass of AgentType, inheriting its methods and overwriting
    as necessary.  Critically, every subclass of AgentType should define class-
    specific static values of the attributes time_vary and time_inv as lists of
    strings.  Each element of time_vary is the name of a field in AgentSubType
    that varies over time in the model.  Each element of time_inv is the name of
    a field in AgentSubType that is constant over time in the model.

    Parameters
    ----------
    solution_terminal : Solution
        A representation of the solution to the terminal period problem of
        this AgentType instance, or an initial guess of the solution if this
        is an infinite horizon problem.
    cycles : int
        The number of times the sequence of periods is experienced by this
        AgentType in their "lifetime".  cycles=1 corresponds to a lifecycle
        model, with a certain sequence of one period problems experienced
        once before terminating.  cycles=0 corresponds to an infinite horizon
        model, with a sequence of one period problems repeating indefinitely.
    pseudo_terminal : bool
        Indicates whether solution_terminal isn't actually part of the
        solution to the problem (as a known solution to the terminal period
        problem), but instead represents a "scrap value"-style termination.
        When True, solution_terminal is not included in the solution; when
        False, solution_terminal is the last element of the solution.
    tolerance : float
        Maximum acceptable "distance" between successive solutions to the
        one period problem in an infinite horizon (cycles=0) model in order
        for the solution to be considered as having "converged".  Inoperative
        when cycles>0.
    max_cycles : int
        Cap on the cycles of an infinite horizon (cycles=0) solve, at least 1,
        default is 5000.  The solve stops once completed_cycles reaches it,
        with a warning if the solution has not converged.  Inoperative when
        cycles>0, or when stationary_method is not "iterate" (those solvers
        have their own limits).
    stopping_rule : str
        How an infinite horizon solve decides that it has converged. 'step'
        (the default) stops when the distance between successive iterates
        falls below tolerance. 'contraction' estimates the per-cycle
        contraction rate r from the last few distances and stops when the
        distance to the fixed point that r implies, distance * r / (1 - r),
        falls below tolerance; near the growth-impatience edge r is close
        to one and the last step understates the remaining distance by
        1 / (1 - r), so 'step' can stop while consumption is still orders
        of magnitude further from the fixed point than the tolerance. When
        the last steps show no contraction (r not below one) the bound does
        not apply and the step rule decides; the report then says so.
    report_convergence : bool
        Whether to attach a report on where convergence stands to the agent
        (convergence_report) and to solution[0] after an infinite horizon
        solve: the last step, the contraction rate and the implied distance
        to the fixed point (zero after a zero step; None, with a note, when
        the last steps show no contraction), and, for models that implement
        convergence_report_hook, the same at the knots nearest the target
        levels of market resources. The default is False.
    verbose : int
        Level of output to be displayed by this instance, default is 1.
    quiet : bool
        Indicator for whether this instance should operate "quietly", default False.
    seed : int
        A seed for this instance's random number generator.
    construct : bool
        Indicator for whether this instance's construct() method should be run
        when initialized (default True). When False, an instance of the class
        can be created even if not all of its attributes can be constructed.
    use_defaults : bool
        Indicator for whether this instance should use the values in the class'
        default dictionary to fill in parameters and constructors for those not
        provided by the user (default True). Setting this to False is useful for
        situations where the user wants to be absolutely sure that they know what
        is being passed to the class initializer, without resorting to defaults.

    Attributes
    ----------
    AgentCount : int
        The number of agents of this type to use in simulation.

    state_vars : list of string
        The string labels for this AgentType's model state variables.
    """

    time_vary_ = []
    time_inv_ = []
    shock_vars_ = []
    state_vars = []
    poststate_vars = []
    market_vars = []
    distributions = []
    default_ = {"params": {}, "solver": NullFunc()}

    def __init__(
        self,
        solution_terminal=None,
        pseudo_terminal=True,
        tolerance=0.000001,
        verbose=1,
        quiet=False,
        seed=0,
        construct=True,
        use_defaults=True,
        max_cycles=5000,
        stopping_rule="step",
        report_convergence=False,
        **kwds,
    ):
        super().__init__()
        params = deepcopy(self.default_["params"]) if use_defaults else {}
        params.update(kwds)

        # Correctly handle constructors that have been passed in kwds
        if "constructors" in self.default_["params"].keys() and use_defaults:
            constructors = deepcopy(self.default_["params"]["constructors"])
        else:
            constructors = {}
        if "constructors" in kwds.keys():
            constructors.update(kwds["constructors"])
        params["constructors"] = constructors

        # Set default track_vars
        if "track_vars" in self.default_.keys() and use_defaults:
            self.track_vars = copy(self.default_["track_vars"])
        else:
            self.track_vars = []

        # Set model file name if possible
        try:
            self.model_file = copy(self.default_["model"])
        except (KeyError, TypeError):
            # Fallback to None if "model" key is missing or invalid for copying
            self.model_file = None

        if solution_terminal is None:
            solution_terminal = NullFunc()

        self.solve_one_period = self.default_["solver"]  # NOQA
        self.solution_terminal = solution_terminal  # NOQA
        self.pseudo_terminal = pseudo_terminal  # NOQA
        self.tolerance = tolerance  # NOQA
        self.max_cycles = max_cycles  # NOQA
        self.stopping_rule = stopping_rule
        self.report_convergence = report_convergence
        self.verbose = verbose
        self.quiet = quiet
        self.seed = seed  # NOQA
        self.state_now = {sv: None for sv in self.state_vars}
        self.state_prev = self.state_now.copy()
        self.controls = {}
        self.shocks = {}
        self.read_shocks = False  # NOQA
        self.shock_history = {}
        self.newborn_init_history = {}
        self.history = {}
        self.assign_parameters(**params)  # NOQA
        self.reset_rng()  # NOQA
        self.bilt = {}
        if construct:
            self.construct()

        # Add instance-level lists and objects
        self.time_vary = deepcopy(self.time_vary_)
        self.time_inv = deepcopy(self.time_inv_)
        self.shock_vars = deepcopy(self.shock_vars_)

    def add_to_time_vary(self, *params):
        """
        Adds any number of parameters to time_vary for this instance.

        Parameters
        ----------
        params : string
            Any number of strings naming attributes to be added to time_vary

        Returns
        -------
        None
        """
        for param in params:
            if param not in self.time_vary:
                self.time_vary.append(param)

    def add_to_time_inv(self, *params):
        """
        Adds any number of parameters to time_inv for this instance.

        Parameters
        ----------
        params : string
            Any number of strings naming attributes to be added to time_inv

        Returns
        -------
        None
        """
        for param in params:
            if param not in self.time_inv:
                self.time_inv.append(param)

    def del_from_time_vary(self, *params):
        """
        Removes any number of parameters from time_vary for this instance.

        Parameters
        ----------
        params : string
            Any number of strings naming attributes to be removed from time_vary

        Returns
        -------
        None
        """
        for param in params:
            if param in self.time_vary:
                self.time_vary.remove(param)

    def del_from_time_inv(self, *params):
        """
        Removes any number of parameters from time_inv for this instance.

        Parameters
        ----------
        params : string
            Any number of strings naming attributes to be removed from time_inv

        Returns
        -------
        None
        """
        for param in params:
            if param in self.time_inv:
                self.time_inv.remove(param)

    def unpack(self, name):
        """
        Unpacks an attribute from a solution object for easier access.
        After the model has been solved, its components (like consumption function)
        reside in the attributes of each element of `ThisType.solution` (e.g. `cFunc`).
        This method creates a (time varying) attribute of the given attribute name
        that contains a list of elements accessible by `ThisType.parameter`.

        Parameters
        ----------
        name: str
            Name of the attribute to unpack from the solution

        Returns
        -------
        none
        """
        # Use list comprehension for better performance instead of loop with append
        if type(self.solution[0]) is dict:
            setattr(self, name, [soln_t[name] for soln_t in self.solution])
        else:
            setattr(self, name, [soln_t.__dict__[name] for soln_t in self.solution])
        self.add_to_time_vary(name)

    def solve(
        self,
        verbose=False,
        presolve=True,
        postsolve=True,
        from_solution=None,
        from_t=None,
        to_t=None,
        pad_back=None,
    ):
        """
        Solve the model for this instance of an agent type by backward induction.
        Loops through the sequence of one period problems, passing the solution
        from period t+1 to the problem for period t.

        Parameters
        ----------
        verbose : bool, optional
            If True, solution progress is printed to screen. Default False.
        presolve : bool, optional
            If True (default), the pre_solve method is run before solving.
        postsolve : bool, optional
            If True (default), the post_solve method is run after solving.
        from_solution: Solution
            If different from None, will be used as the starting point of backward
            induction, instead of self.solution_terminal.
        from_t : int or None
            If not None, indicates which period of the model the solver should start
            from. It should usually only be used in combination with from_solution.
            Stands for the time index that from_solution represents, and thus is
            only compatible with cycles=1 and will be reset to None otherwise.
        to_t : int or None
            If not None, the solver goes back only "to t": it solves the periods
            from the last one down to period to_t, inclusive, and stops there.
            Periods before to_t are not solved, so solution[0] is the solution
            for period to_t unless pad_back is used. Must satisfy
            0 <= to_t < T, where T is from_t if it is given and the number of
            periods in the cycle otherwise. Only compatible with cycles=1; a
            ValueError is raised otherwise. Combined with from_t, the solver
            solves periods from_t-1 down to to_t, so a model can be solved back
            to some period, changed ("hot swapped"), and then solved the rest of
            the way with from_solution=solution[to_t] and from_t=to_t.
        pad_back : object or None
            Only used when to_t is given. If not None, this object is used as
            solution[t] for every period t before to_t, so that the time indexing
            of the solution is the same as for a complete solve. The same object
            (not a copy) fills every one of those periods. If None (default),
            the solution is not padded.

        Returns
        -------
        none
        """

        # Ignore floating point "errors". Numpy calls it "errors", but really it's excep-
        # tions with well-defined answers such as 1.0/0.0 that is np.inf, -1.0/0.0 that is
        # -np.inf, np.inf/np.inf is np.nan and so on.
        with np.errstate(
            divide="ignore", over="ignore", under="ignore", invalid="ignore"
        ):
            if presolve:
                self.pre_solve()  # Do pre-solution stuff
            self.solution = solve_agent(
                self,
                verbose,
                from_solution,
                from_t,
                to_t,
                pad_back,
            )  # Solve the model by backward induction
            if postsolve:
                self.post_solve()  # Do post-solution stuff

    def reset_rng(self):
        """
        Reset the random number generator and all distributions for this type.
        Type-checking for lists is to handle the following three cases:

        1) The target is a single distribution object
        2) The target is a list of distribution objects (probably time-varying)
        3) The target is a nested list of distributions, as in ConsMarkovModel.
        """
        self.RNG = np.random.default_rng(self.seed)
        for name in self.distributions:
            if not hasattr(self, name):
                continue

            dstn = getattr(self, name)
            if isinstance(dstn, list):
                for D in dstn:
                    if isinstance(D, list):
                        for d in D:
                            d.reset()
                    else:
                        D.reset()
            else:
                dstn.reset()

    def check_elements_of_time_vary_are_lists(self):
        """
        A method to check that elements of time_vary are lists.
        """
        for param in self.time_vary:
            if not hasattr(self, param):
                continue
            if not isinstance(
                getattr(self, param),
                (IndexDistribution,),
            ):
                assert type(getattr(self, param)) == list, (
                    param
                    + " is not a list or time varying distribution,"
                    + " but should be because it is in time_vary"
                )

    def check_restrictions(self):
        """
        A method to check that various restrictions are met for the model class.
        """
        return

    def solve_stationary(self, verbose=False):
        """Solve an infinite-horizon problem for its stationary solution directly.

        ``solve_agent`` calls this instead of iterating cycles when the
        agent's ``stationary_method`` is not ``"iterate"``.  Models that have
        such a solver override it; this default has none.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no stationary solver for "
            f"stationary_method={getattr(self, 'stationary_method', None)!r}."
        )

    def pre_solve(self):
        """
        A method that is run immediately before the model is solved, to check inputs or to prepare
        the terminal solution, perhaps.

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        self.check_restrictions()
        self.check_elements_of_time_vary_are_lists()
        return None

    def post_solve(self):
        """
        A method that is run immediately after the model is solved, to finalize
        the solution in some way.  Does nothing here.

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        return None

    def convergence_report_hook(self, solution_now, solution_last, info):
        """
        Model-specific part of the convergence report (see report_convergence):
        returns a dictionary merged into the report. The base class adds
        nothing; consumption models add the target levels of market resources
        and the state of convergence at the knots nearest them.

        Parameters
        ----------
        solution_now : Solution
            The converged solution of the one period problem.
        solution_last : Solution
            The iterate before it.
        info : dict
            The report so far: cycles, last_step, contraction_rate,
            implied_distance, tolerance, stopping_rule.

        Returns
        -------
        extra : dict
        """
        return {}

    def get_market_params(self, mkt, construct=True):
        """
        Fetch data named in class attribute market_vars and assign it as attributes
        (and parameters) of self. By default, the construct method is run within
        this method, because the market parameters often have information needed to
        "complete" the microeconomic problem.

        This method is called automatically by the Market.give_agent_params()
        method for all agents.

        Parameters
        ----------
        mkt : Market
            Market to which this AgentType belongs.
        construct : bool
            Indicator for whether constructed attributes should be updated after
            fetching data / parameters from mkt (default True)

        Returns
        -------
        None
        """
        temp_dict = {}
        for name in self.market_vars:
            temp_dict[name] = copy(getattr(mkt, name))
        self.assign_parameters(**temp_dict)
        if construct:
            self.construct()

    def initialize_sym(self, **kwargs):
        """
        Use the new simulator structure to build a simulator from the agents'
        attributes, storing it in a private attribute.
        """
        # The model files draw a newborn's shocks like everyone else's
        if not getattr(self, "NewbornPermShk", True):
            raise NotImplementedError(
                "The model-file simulator does not read NewbornPermShk, so it "
                "cannot give newborns a permanent shock of 1. Use simulate() instead."
            )
        self.reset_rng()  # ensure seeds are set identically each time
        self._simulator = make_simulator_from_agent(self, **kwargs)
        self._simulator.reset()

    def find_target(self, target_var, force_list=False, **kwargs):
        r"""
        Find the "target" level of a named variable such that $E[\Delta x] = 0$,
        with $E[\Delta x-\epsilon] > 0$ and $E[\Delta x+\epsilon] < 0$ (locally stable).
        Returns a single real value if there is only one target, and a list if multiple;
        returns np.nan if no target is found. Pass force_list=True to always get a list.
        See documentation for HARK.simulator.find_target_state for more options.
        """
        if not hasattr(self, "solution"):
            raise AttributeError("Model must be solved before using find_target!")
        temp_simulator = make_simulator_from_agent(self)
        target_vals = temp_simulator.find_target_state(target_var, **kwargs)
        if force_list:
            return target_vals
        if len(target_vals) == 0:
            return np.nan
        elif len(target_vals) == 1:
            return target_vals[0]
        else:
            return target_vals

    def initialize_sim(self):
        """
        Prepares this AgentType for a new simulation.  Resets the internal random number generator,
        makes initial states for all agents (using sim_birth), clears histories of tracked variables.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if not hasattr(self, "T_sim"):
            raise Exception(
                "To initialize simulation variables it is necessary to first "
                + "set the attribute T_sim to the largest number of observations "
                + "you plan to simulate for each agent including re-births."
            )
        elif self.T_sim <= 0:
            raise Exception(
                "T_sim represents the largest number of observations "
                + "that can be simulated for an agent, and must be a positive number."
            )

        self.reset_rng()
        self.t_sim = 0
        all_agents = np.ones(self.AgentCount, dtype=bool)
        blank_array = np.empty(self.AgentCount)
        blank_array[:] = np.nan
        for var in self.state_vars:
            self.state_now[var] = copy(blank_array)

        # Number of periods since agent entry
        self.t_age = np.zeros(self.AgentCount, dtype=int)
        # Which cycle period each agent is on
        self.t_cycle = np.zeros(self.AgentCount, dtype=int)
        self.sim_birth(all_agents)

        # If we are asked to use existing shocks and a set of initial conditions
        # exist, use them
        if self.read_shocks and bool(self.newborn_init_history):
            for var_name in self.state_now:
                # Check that we are actually given a value for the variable
                if var_name in self.newborn_init_history.keys():
                    if self._is_idio_state(var_name):
                        self.state_now[var_name] = self.newborn_init_history[var_name][
                            0
                        ]

                else:
                    warn(
                        "The option for reading shocks was activated but "
                        + "the model requires state "
                        + var_name
                        + ", not contained in "
                        + "newborn_init_history."
                    )

        self.clear_history()

    def _export_single_var_by_time(self, history, var, t, dtype):
        """
        Mode 1a: single variable, by_age=False.

        Returns a DataFrame whose columns are simulation periods (t_sim) and
        whose rows are agent indices.  When t is None all T_sim periods are
        included; when t is an array only those periods are included.
        """
        try:
            data = history[var]
        except KeyError:
            raise KeyError("Variable named " + var + " not found in simulated data!")

        if t is None:
            cols = [str(i) for i in range(self.T_sim)]
            df = DataFrame(data=data.T, columns=cols, dtype=dtype)
        else:
            cols = [str(t_val) for t_val in t]
            df = DataFrame(data=data[t, :].T, columns=cols, dtype=dtype)
        return df

    def _export_single_var_by_age(self, history, var, age, t, dtype, sym):
        """
        Mode 1b: single variable, by_age=True.

        Returns a DataFrame whose columns are within-agent model ages (t_age)
        and whose rows are individual agent lifetimes.  Observations after
        death (or before birth) are NaN.  When t is None all ages up to
        max(t_age) are included; when t is an array only those ages are used.
        The sym flag controls newborn detection: age == 0 when sym is True,
        age == 1 when sym is False.
        """
        try:
            data = history[var]
        except KeyError:
            raise KeyError("Variable named " + var + " not found in simulated data!")

        # Determine which ages to include and mark qualifying observations
        if t is None:
            age_set = np.arange(np.max(age) + 1)
            in_age_set = np.ones_like(data, dtype=bool)
        else:
            age_set = t
            in_age_set = np.zeros_like(data, dtype=bool)
            for j in age_set:
                these = age == j
                in_age_set[these] = True

        # Locate newborns to determine the number of individual lifetimes (rows)
        newborns = age == 0 if sym else age == 1
        T = age_set.size  # number of age columns
        N = np.sum(newborns)  # number of agent lifetimes (rows)
        out = np.full((N, T), np.nan)

        # Extract each individual's sequence and place it into the output array
        n = 0
        for i in range(self.AgentCount):
            data_i = data[:, i]
            births = np.where(newborns[:, i])[0]
            K = births.size
            for k in range(K):
                start = births[k]
                stop = births[k + 1] if (k < K - 1) else self.T_sim
                use = in_age_set[start:stop, i]
                temp = data_i[start:stop][use]
                out[n, : temp.size] = temp
                n += 1

        cols = [str(a) for a in age_set]
        df = DataFrame(data=out, columns=cols, dtype=dtype)
        return df

    def _export_single_t_by_time(self, history, var_list, t, dtype):
        """
        Mode 2a: single time period, by_age=False.

        Returns a DataFrame with one row per agent and one column per variable,
        drawn from the absolute simulation period t (i.e. history[name][t, :]).
        """
        K = len(var_list)
        N = self.AgentCount
        out = np.full((N, K), np.nan)
        for k, name in enumerate(var_list):
            out[:, k] = history[name][t, :]
        df = DataFrame(data=out, columns=var_list, dtype=dtype)
        return df

    def _export_single_t_by_age(self, history, var_list, age, t, dtype):
        """
        Mode 2b: single time period, by_age=True.

        Returns a DataFrame with one row per agent-period at which t_age == t
        and one column per variable.
        """
        right_age = age == t
        N = np.sum(right_age)
        K = len(var_list)
        out = np.full((N, K), np.nan)
        for k, name in enumerate(var_list):
            out[:, k] = history[name][right_age]
        df = DataFrame(data=out, columns=var_list, dtype=dtype)
        return df

    def export_to_df(self, var=None, t=None, by_age=False, dtype=None, sym=False):
        """
        Export an AgentType instance's simulated data to a pandas dataframe object.
        There are four construction modes depending on the arguments passed:

        1a) If exactly one simulated variable is named as var and by_age is False,
            then the dataframe will contain T_sim columns, each representing one
            simulated period in absolute simulation time t_sim. Each row of the
            dataframe will represent one *agent index* of the population, with death
            and replacement occurring within a row. Optionally, argument t can be
            provided as an array to specify which periods to include (default all).

        1b) If exactly one simulated variable is named as var and by_age is True,
            then the dataframe's columns will correspond to within-agent model age
            t_age. Each row of the dataframe will represent one specific agent from
            model entry (t_age=0) to model death. All observations after death will
            be NaN. Optionally, argument t can be provided as an array to specify
            which ages to include (default all). Number of columns in dataframe will
            depend on max(t_age) and/or argument t.

        2a) If an integer is provided as t and by_age is False, then each column of
            the dataframe will represent a different simulated variable, using the
            value for the specified absolute simulated period t=t_sim. Optionally,
            the var argument can be provided as a list of strings naming which var-
            iables should be included in the dataframe (default all).

        2b) If an integer is provided as t and by_age is True, then each column of
            the dataframe will represent a different simulated variable, taken from
            all agent-periods at which t == t_age, within-agent model age. Optionally,
            the var argument can be provided as a list of strings naming which var-
            iables should be included in the dataframe (default all).

        In summary, *either* var should be a single string *or* t should be an integer.
        Any other combination of var and t will raise an exception.

        Parameters
        ----------
        var : str or [str] or None
            If a single string is provided, it represents the name of the one simulated
            variable to export. If a list of strings, then the argument t must also be
            provided to indicate which time period the dataframe will represent. Name(s)
            must correspond to a key for history or hystory dictionary (i.e. named in track_vars).
            If not provided, then all keys in history or hystory are included.
        t : int or np.array or None
            If an integer, indicates which one period will be included in the dataframe.
            When by_age is False (default), t refers to absolute simulated time t_sim:
            literally the t-th row of history[key]. When by_age is True, t refers to
            within-agent model age t_age; the dataframe will include all agent-periods
            where the agent has exactly t_age==t. If var is a single string, then t is
            an optional input as an array of periods (or ages) to include (default all).
        by_age : bool
            Indicator for whether observation selection should be on the basis of absolute
            simulated time t_sim or within-agent model age t_age. If True, then t_age
            must be in track_vars so that it appears in the simulated data. Additionally,
            argument dtype should *not* be provided when by_age is True, as this will
            result in NaNs being cast to a datatype that doesn't necessarily support them.
        dtype : type or None
            Optional data type to cast the dataframe. By default, uses the datatype from
            the entry in history or hystory.
        sym : bool
            Indicator for whether the dataframe should look for simulated data in the
            history (False, default) or hystory (True) dictionary attribute. This option
            will be deprecated in the future when legacy simulation methods are removed.

        Returns
        -------
        df : pandas.DataFrame
            The requested dataframe, constructed from this instance's simulated data.
        """
        # Validate arguments
        single_var = type(var) is str
        single_t = isinstance(t, (int, np.integer))
        if not (single_var ^ single_t):
            raise ValueError(
                "Either var must be a single string, or t must be a single integer!"
            )
        if dtype is not None and by_age:
            raise ValueError(
                "Can't specify dtype when using by_age is True because of potential incompatibility with representing NaN"
            )

        # Get the relevant history dictionary (deprecate in future)
        history = self.hystory if sym else self.history

        # Retrieve age array once if needed (raises a clear error when missing)
        if by_age:
            try:
                age = history["t_age"]
            except KeyError:
                raise KeyError(
                    "t_age must be in track_vars if by_age=True will be used!"
                )

        # Route to the appropriate private method
        if single_var and not by_age:
            return self._export_single_var_by_time(history, var, t, dtype)
        elif single_var and by_age:
            return self._export_single_var_by_age(history, var, age, t, dtype, sym)
        else:  # single_t
            # Build and validate the variable list
            if var is None:
                var_list = list(history.keys())
            else:
                var_list = copy(var)
                sim_keys = list(history.keys())
                for name in var_list:
                    if name not in sim_keys:
                        raise KeyError(
                            "Variable called " + name + " not found in simulation data!"
                        )
            if by_age:
                return self._export_single_t_by_age(history, var_list, age, t, dtype)
            else:
                return self._export_single_t_by_time(history, var_list, t, dtype)

    def _is_idio_state(self, var_name):
        """Whether ``state_now[var_name]`` is a per-agent (idiosyncratic) array.

        Anything that is not an ndarray of length ``self.AgentCount`` counts as
        aggregate here (typically a scalar set by the Market or shared across
        agents, but the check admits any non-ndarray value); only idiosyncratic
        state arrays should be replaced from newborn histories.
        """
        value = self.state_now[var_name]
        return isinstance(value, np.ndarray) and len(value) == self.AgentCount

    def _sim_period_prologue(self):
        """Shared ``sim_one_period`` setup: validate, mortality, rotate states, shocks.

        Subclasses with a non-default state/control structure (e.g. staged
        models) call this prologue and the matching ``_sim_period_epilogue``
        instead of duplicating the boilerplate.

        In the state-rotation loop, every entry is carried into ``state_prev``
        but only ndarray entries are blanked. Non-array entries are
        aggregates, probably being set by the Market, so leaving them in place
        is deliberate rather than an oversight.

        Blanking fills with ``nan`` rather than ``np.empty``: a state that no
        later step writes then surfaces as ``nan`` instead of as whatever the
        freed buffer held, which is usually the previous period's values and so
        reads as plausible data. See issue #1809.
        """
        if not hasattr(self, "solution"):
            raise Exception(
                "Model instance does not have a solution stored. To simulate,"
                " it is necessary to run the `solve()` method first."
            )
        self.get_mortality()
        for var in self.state_now:
            self.state_prev[var] = self.state_now[var]
            if isinstance(self.state_now[var], np.ndarray):
                self.state_now[var] = np.full(self.AgentCount, np.nan)
        if self.read_shocks:
            self.read_shocks_from_history()
        else:
            self.get_shocks()

    def _sim_period_epilogue(self):
        """Advance ``t_age``/``t_cycle`` after ``sim_one_period`` body finishes."""
        self.t_age = self.t_age + 1
        self.t_cycle = self.t_cycle + 1
        self.t_cycle[self.t_cycle == self.T_cycle] = 0

    def sim_one_period(self):
        """
        Simulates one period for this type.  Calls the methods get_mortality(), get_shocks() or
        read_shocks, get_states(), get_controls(), and get_poststates().  These should be defined for
        AgentType subclasses, except get_mortality (define its components sim_death and sim_birth
        instead) and read_shocks.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._sim_period_prologue()
        self.get_states()
        self.post_state_hook()  # Extension point: adjust states before controls
        self.get_controls()
        self.get_poststates()
        self._sim_period_epilogue()

    def post_state_hook(self):
        """
        Extension point invoked by sim_one_period() between get_states() and
        get_controls().  The default implementation does nothing.

        Mixins and subclasses can override this to adjust state variables
        after they are determined but before controls are computed (e.g.
        cross-sectional moment normalization for variance reduction).

        Note: classes that override sim_one_period() itself without calling
        super() (e.g. ConsRiskyContribModel, the Monte Carlo simulators) do
        not invoke this hook; overrides intended for such classes must be
        wired into their own pipelines.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        pass

    def make_shock_history(self, shuffle=False):
        """
        Makes a pre-specified history of shocks for the simulation, by
        delegating to :meth:`_make_shock_history`.

        Parameters
        ----------
        shuffle : bool
            When True, temporarily enables the opt-in low-variance draw
            modes (``income_shuffle`` and ``markov_shuffle``, where the
            composed class defines them) while the history is pre-drawn,
            restoring their prior values afterwards.  Default False: the
            pre-drawn history is generated exactly as before.

        Returns
        -------
        None
        """
        if not shuffle:
            return self._make_shock_history()
        saved = {
            k: getattr(self, k)
            for k in ("income_shuffle", "markov_shuffle")
            if hasattr(self, k)
        }
        for k in saved:
            setattr(self, k, True)
        try:
            return self._make_shock_history()
        finally:
            for k, v in saved.items():
                setattr(self, k, v)

    def _make_shock_history(self):
        """
        Makes a pre-specified history of shocks for the simulation.  Shock variables should be named
        in self.shock_vars, a list of strings that is subclass-specific.  This method runs a subset
        of the standard simulation loop by simulating only mortality and shocks; each variable named
        in shock_vars is stored in a T_sim x AgentCount array in history dictionary self.history[X].
        Automatically sets self.read_shocks to True so that these pre-specified shocks are used for
        all subsequent calls to simulate().

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # Re-initialize the simulation
        self.initialize_sim()

        # Make blank history arrays for each shock variable (and mortality)
        for var_name in self.shock_vars:
            self.shock_history[var_name] = (
                np.zeros((self.T_sim, self.AgentCount)) + np.nan
            )
        self.shock_history["who_dies"] = np.zeros(
            (self.T_sim, self.AgentCount), dtype=bool
        )

        # Also make blank arrays for the draws of newborns' initial conditions
        for var_name in self.state_vars:
            self.newborn_init_history[var_name] = (
                np.zeros((self.T_sim, self.AgentCount)) + np.nan
            )

        # Record the initial condition of the newborns created by
        # initialize_sim -> sim_births
        for var_name in self.state_vars:
            if self._is_idio_state(var_name):
                self.newborn_init_history[var_name][self.t_sim] = self.state_now[
                    var_name
                ]
            else:
                # Aggregate state is a scalar. Assign it to every agent.
                self.newborn_init_history[var_name][self.t_sim, :] = self.state_now[
                    var_name
                ]

        # Make and store the history of shocks for each period
        for t in range(self.T_sim):
            # Deaths
            self.get_mortality()
            self.shock_history["who_dies"][t, :] = self.who_dies

            # Initial conditions of newborns
            if self.who_dies.any():
                for var_name in self.state_vars:
                    if self._is_idio_state(var_name):
                        self.newborn_init_history[var_name][t, self.who_dies] = (
                            self.state_now[var_name][self.who_dies]
                        )
                    else:
                        self.newborn_init_history[var_name][t, self.who_dies] = (
                            self.state_now[var_name]
                        )

            # Other Shocks
            self.get_shocks()
            for var_name in self.shock_vars:
                self.shock_history[var_name][t, :] = self.shocks[var_name]

            self.t_sim += 1
            self.t_age = self.t_age + 1  # Age all consumers by one period
            self.t_cycle = self.t_cycle + 1  # Age all consumers within their cycle
            self.t_cycle[self.t_cycle == self.T_cycle] = (
                0  # Resetting to zero for those who have reached the end
            )

        # Flag that shocks can be read rather than simulated
        self.read_shocks = True

    def get_mortality(self):
        """
        Simulates mortality or agent turnover according to some model-specific rules named sim_death
        and sim_birth (methods of an AgentType subclass).  sim_death takes no arguments and returns
        a Boolean array of size AgentCount, indicating which agents of this type have "died" and
        must be replaced.  sim_birth takes such a Boolean array as an argument and generates initial
        post-decision states for those agent indices.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if self.read_shocks:
            who_dies = self.shock_history["who_dies"][self.t_sim, :]
            # Instead of simulating births, assign the saved newborn initial conditions
            if who_dies.any():
                for var_name in self.state_now:
                    if var_name in self.newborn_init_history.keys():
                        if self._is_idio_state(var_name):
                            self.state_now[var_name][who_dies] = (
                                self.newborn_init_history[var_name][
                                    self.t_sim, who_dies
                                ]
                            )

                    else:
                        warn(
                            "The option for reading shocks was activated but "
                            + "the model requires state "
                            + var_name
                            + ", not contained in "
                            + "newborn_init_history."
                        )

                # Reset ages of newborns
                self.t_age[who_dies] = 0
                self.t_cycle[who_dies] = 0
        else:
            who_dies = self.sim_death()
            self.sim_birth(who_dies)
        self.who_dies = who_dies
        return None

    def sim_death(self):
        """
        Determines which agents in the current population "die" or should be replaced.  Takes no
        inputs, returns a Boolean array of size self.AgentCount, which has True for agents who die
        and False for those that survive. Returns all False by default, must be overwritten by a
        subclass to have replacement events.

        Parameters
        ----------
        None

        Returns
        -------
        who_dies : np.array
            Boolean array of size self.AgentCount indicating which agents die and are replaced.
        """
        who_dies = np.zeros(self.AgentCount, dtype=bool)
        return who_dies

    def sim_birth(self, which_agents):  # pragma: nocover
        """
        Makes new agents for the simulation.  Takes a boolean array as an input, indicating which
        agent indices are to be "born".  Does nothing by default, must be overwritten by a subclass.

        Parameters
        ----------
        which_agents : np.array(Bool)
            Boolean array of size self.AgentCount indicating which agents should be "born".

        Returns
        -------
        None
        """
        raise Exception("AgentType subclass must define method sim_birth!")

    def get_shocks(self):  # pragma: nocover
        """
        Gets values of shock variables for the current period.  Does nothing by default, but can
        be overwritten by subclasses of AgentType.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        return None

    def read_shocks_from_history(self):
        """
        Reads values of shock variables for the current period from history arrays.
        For each variable X named in self.shock_vars, this attribute of self is
        set to self.history[X][self.t_sim,:].

        This method is only ever called if self.read_shocks is True.  This can
        be achieved by using the method make_shock_history() (or manually after
        storing a "handcrafted" shock history).

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        for var_name in self.shock_vars:
            self.shocks[var_name] = self.shock_history[var_name][self.t_sim, :]

    def get_states(self):
        """
        Gets values of state variables for the current period.
        By default, calls transition function and assigns values
        to the state_now dictionary.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        new_states = self.transition()

        # States are assigned by POSITION, so the order of state_vars and the
        # order of transition()'s return must agree. Reordering state_vars
        # silently lands each value on a different state.
        #
        # A short return is deliberate and common: GenIncProcessConsumerType
        # declares five states and returns three, leaving aLvl and aNrm to be
        # written by name in get_poststates. So this cannot require equality.
        # It can reject the opposite mistake, a return longer than the state
        # list, whose tail the loop below would silently drop.
        if len(new_states) > len(self.state_now):
            raise ValueError(
                f"{type(self).__name__}.transition() returned "
                f"{len(new_states)} values but there are only "
                f"{len(self.state_now)} states to assign them to, so the last "
                f"{len(new_states) - len(self.state_now)} would be discarded. "
                "States are assigned by position; check that the return order "
                "matches state_vars."
            )

        for i, var in enumerate(self.state_now):
            # a hack for now to deal with 'post-states'
            if i < len(new_states):
                self.state_now[var] = new_states[i]

    def transition(self):  # pragma: nocover
        """

        Parameters
        ----------
        None

        [Eventually, to match dolo spec:
        exogenous_prev, endogenous_prev, controls, exogenous, parameters]

        Returns
        -------

        endogenous_state: ()
            Tuple with new values of the endogenous states
        """
        return ()

    def get_controls(self):  # pragma: nocover
        """
        Gets values of control variables for the current period, probably by using current states.
        Does nothing by default, but can be overwritten by subclasses of AgentType.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        return None

    def get_poststates(self):
        """
        Gets values of post-decision state variables for the current period,
        probably by current
        states and controls and maybe market-level events or shock variables.
        Does nothing by
        default, but can be overwritten by subclasses of AgentType.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        return None

    def symulate(self, T=None):
        """
        Run the new simulation structure, with history results written to the
        hystory attribute of self. The model-file simulator places newborns at a
        fixed level (the stationary economy) and does not yet carry the aggregate
        trend, so a population-style run (the dead replaced by newborns) of an
        agent whose PermGroFacAgg is not one, which simulate() would run as a
        growing economy, is refused rather than silently simulated as a different
        economy (see HARK.SSJutils, Two economies). A cohort-style run
        (stop_dead=False) places no later cohorts, so the trend plays no role and
        it proceeds.
        """
        agg = float(
            np.asarray(getattr(self, "PermGroFacAgg", 1.0), dtype=float).ravel()[0]
        )
        sim = self._simulator
        places_newborns = sim.stop_dead and sim.replace_dead
        if agg != 1.0 and places_newborns and has_newborn_cohorts(self):
            raise ValueError(
                "The agent's PermGroFacAgg is {:.6g}, a growing economy; ".format(agg)
                + "the model-file simulator places newborns at a fixed level and "
                "does not carry that trend. Set PermGroFacAgg = 1.0 for a stationary "
                "economy, or use simulate() for the growing one. (A cohort-style run, "
                "initialize_sym(stop_dead=False), places no later cohorts and is not "
                "affected.)"
            )
        self._simulator.simulate(T)
        self.hystory = self._simulator.history

    def describe_model(self, display=True):
        """
        Print to screen information about this agent's model, based on its model
        file. This is useful for learning about outcome variable names for tracking
        during simulation, or for use with sequence space Jacobians.
        """
        if not hasattr(self, "_simulator"):
            self.initialize_sym()
        self._simulator.describe(display=display)

    def simulate(self, sim_periods=None):
        """
        Simulates this agent type for a given number of periods. Defaults to self.T_sim,
        or all remaining periods to simulate (T_sim - t_sim). Records histories of
        attributes named in self.track_vars in self.history[varname].

        Parameters
        ----------
        sim_periods : int or None
            Number of periods to simulate. Default is all remaining periods (usually T_sim).

        Returns
        -------
        history : dict
            The history tracked during the simulation.
        """
        if not hasattr(self, "t_sim"):
            raise Exception(
                "It seems that the simulation variables were not initialize before calling "
                + "simulate(). Call initialize_sim() to initialize the variables before calling simulate() again."
            )

        if not hasattr(self, "T_sim"):
            raise Exception(
                "This agent type instance must have the attribute T_sim set to a positive integer."
                + "Set T_sim to match the largest dataset you might simulate, and run this agent's"
                + "initialize_sim() method before running simulate() again."
            )

        if sim_periods is not None and self.T_sim < sim_periods:
            raise Exception(
                "To simulate, sim_periods has to be larger than the maximum data set size "
                + "T_sim. Either increase the attribute T_sim of this agent type instance "
                + "and call the initialize_sim() method again, or set sim_periods <= T_sim."
            )

        # Ignore floating point "errors". Numpy calls it "errors", but really it's excep-
        # tions with well-defined answers such as 1.0/0.0 that is np.inf, -1.0/0.0 that is
        # -np.inf, np.inf/np.inf is np.nan and so on.
        with np.errstate(
            divide="ignore", over="ignore", under="ignore", invalid="ignore"
        ):
            if sim_periods is None:
                sim_periods = self.T_sim - self.t_sim

            for t in range(sim_periods):
                self.sim_one_period()

                for var_name in self.track_vars:
                    if var_name in self.state_now:
                        self.history[var_name][self.t_sim, :] = self.state_now[var_name]
                    elif var_name in self.shocks:
                        self.history[var_name][self.t_sim, :] = self.shocks[var_name]
                    elif var_name in self.controls:
                        self.history[var_name][self.t_sim, :] = self.controls[var_name]
                    else:
                        if var_name == "who_dies" and self.t_sim > 1:
                            self.history[var_name][self.t_sim - 1, :] = getattr(
                                self, var_name
                            )
                        else:
                            self.history[var_name][self.t_sim, :] = getattr(
                                self, var_name
                            )
                self.t_sim += 1

    def clear_history(self):
        """
        Clears the histories of the attributes named in self.track_vars.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        for var_name in self.track_vars:
            self.history[var_name] = np.empty((self.T_sim, self.AgentCount))
            self.history[var_name].fill(np.nan)

    def make_basic_SSJ(self, shock, outcomes, grids, **kwargs):
        """
        Construct and return sequence space Jacobian matrices for specified outcomes
        with respect to specified "shock" variable. This "basic" method only works
        for "one period infinite horizon" models (cycles=0, T_cycle=1) and for life-
        cycle models (cycles=1). See documentation for simulator.make_basic_SSJ_matrices
        and simulator.make_flat_LC_SSJ_matrices for more information. The Jacobians
        describe the economy the agent simulates: an agent whose PermGroFacAgg is
        not one must be told which economy is meant (see HARK.SSJutils, Two
        economies).
        """
        if (self.cycles == 0) and (self.T_cycle == 1):
            return make_basic_SSJ_matrices(self, shock, outcomes, grids, **kwargs)
        elif self.cycles == 1:
            return make_flat_LC_SSJ_matrices(self, shock, outcomes, grids, **kwargs)
        else:
            raise ValueError(
                "Can only make HA-SSJ matrices for infinite horizon or life-cycle models!"
            )

    def calc_impulse_response_manually(self, shock, outcomes, grids, **kwargs):
        """
        Calculate and return the impulse response(s) of a perturbation to the shock
        parameter in period t=s, essentially computing one column of the sequence
        space Jacobian matrix manually. This "basic" method only works for "one
        period infinite horizon" models (cycles=0, T_cycle=1). See documentation
        for simulator.calc_shock_response_manually for more information.
        """
        return calc_shock_response_manually(self, shock, outcomes, grids, **kwargs)


def solve_agent(
    agent, verbose, from_solution=None, from_t=None, to_t=None, pad_back=None
):
    """
    Solve the dynamic model for one agent type using backwards induction. This
    function iterates on "cycles" of an agent's model either a given number of
    times or until solution convergence if an infinite horizon model is used
    (with agent.cycles = 0).

    Parameters
    ----------
    agent : AgentType
        The microeconomic AgentType whose dynamic problem
        is to be solved.
    verbose : boolean
        If True, solution progress is printed to screen (when cycles != 1).
    from_solution: Solution
        If different from None, will be used as the starting point of backward
        induction, instead of self.solution_terminal
    from_t : int or None
        If not None, indicates which period of the model the solver should start
        from. It should usually only be used in combination with from_solution.
        Stands for the time index that from_solution represents, and thus is
        only compatible with cycles=1 and will be reset to None otherwise.
    to_t : int or None
        If not None, the earliest period to solve: periods before to_t are
        not solved, so the first element of the solution is for period to_t
        unless pad_back is used. Only compatible with cycles=1; a ValueError
        is raised otherwise. See AgentType.solve.
    pad_back : object or None
        If not None and to_t is given, this object is used as the solution
        for every period before to_t, so that solution[t] is for period t.

    Returns
    -------
    solution : [Solution]
        A list of solutions to the one period problems that the agent will
        encounter in his "lifetime".
    """
    # Solving back only "to t" is defined for a single pass through the cycle
    if to_t is not None and agent.cycles != 1:
        raise ValueError(
            f"to_t can only be used with cycles=1; this agent has cycles={agent.cycles}."
        )

    # Check to see whether this is an (in)finite horizon problem
    method = getattr(agent, "stationary_method", "iterate")
    if method != "iterate":
        if agent.cycles != 0 or from_solution is not None:
            raise ValueError(
                f"stationary_method={method!r} applies to an infinite-horizon solve "
                f"(cycles=0) from the terminal solution; this agent has cycles={agent.cycles}."
            )
        return agent.solve_stationary(verbose)
    cycles_left = agent.cycles  # NOQA
    infinite_horizon = cycles_left == 0  # NOQA

    if from_solution is None:
        solution_last = agent.solution_terminal  # NOQA
    else:
        solution_last = from_solution
    if agent.cycles != 1:
        from_t = None

    # Initialize the solution, which includes the terminal solution if it's not a pseudo-terminal period
    solution = []
    if not agent.pseudo_terminal:
        solution.insert(0, deepcopy(solution_last))

    # Initialize the process, then loop over cycles
    go = True  # NOQA
    completed_cycles = 0  # NOQA
    max_cycles = getattr(agent, "max_cycles", 5000)  # NOQA  - escape clause
    warned_nan = False  # warn once per solve about a nan distance
    stopping_rule = getattr(agent, "stopping_rule", "step")
    if stopping_rule not in ("step", "contraction"):
        raise ValueError(
            "stopping_rule must be 'step' or 'contraction', got " + repr(stopping_rule)
        )
    if infinite_horizon and not (isinstance(max_cycles, Real) and max_cycles >= 1):
        raise ValueError(
            "max_cycles must be a number, at least 1, got " + repr(max_cycles)
        )
    distance_history = []  # the distances between successive iterates
    contraction_rate = np.nan
    implied_distance = np.nan
    step_rule_decides = True  # whether the last stopping test was the step rule's
    solution_prev = None  # the iterate before solution_last, for the report
    if verbose:
        t_last = time()
    while go:
        # Solve a cycle of the model, recording it if horizon is finite
        solution_cycle = solve_one_cycle(agent, solution_last, from_t, to_t)
        if not infinite_horizon:
            solution = solution_cycle + solution

        # Check for termination: identical solutions across
        # cycle iterations or run out of cycles
        solution_now = solution_cycle[0]
        if infinite_horizon:
            if completed_cycles > 0:
                solution_distance = distance_metric(solution_now, solution_last)
                agent.solution_distance = (
                    solution_distance  # Add these attributes so users can
                )
                agent.completed_cycles = (
                    completed_cycles  # query them to see if solution is ready
                )
                # A distance that is not finite is not convergence. An inf one
                # already kept the loop going; a nan one (as when the solution
                # holds nans) stopped it, since nan > tolerance is False, so it
                # is warned about.
                finite = np.isfinite(solution_distance)
                if np.isnan(solution_distance) and not warned_nan:
                    warn(
                        f"The distance between iterates is nan after cycle "
                        f"{completed_cycles}; solve_agent treats it as not "
                        "converged."
                    )
                    warned_nan = True
                distance_history.append(solution_distance)
                if (
                    stopping_rule == "contraction"
                    and finite
                    and len(distance_history) >= 3
                ):
                    # The per-cycle contraction rate, floored over the last
                    # three ratios (the knot at which the distance is attained
                    # moves, which makes a single ratio jump around); the
                    # distance still to travel is the geometric tail. Only
                    # ratios of finite distances count. A distance that is not
                    # finite is left to the step rule below, which keeps going.
                    recent = distance_history[-4:]
                    ratios = [
                        recent[i] / recent[i - 1]
                        for i in range(1, len(recent))
                        if np.isfinite(recent[i])
                        and np.isfinite(recent[i - 1])
                        and recent[i - 1] > 0.0
                    ]
                    contraction_rate = max(ratios) if ratios else np.nan
                    implied_distance = _implied_distance(
                        solution_distance, contraction_rate
                    )
                    agent.contraction_rate = contraction_rate
                    agent.implied_distance = implied_distance
                    # None: no contraction observed, so the bound does not
                    # apply and the step rule decides
                    step_rule_decides = implied_distance is None
                    bound = solution_distance if step_rule_decides else implied_distance
                    converged = bound <= agent.tolerance
                else:
                    step_rule_decides = True
                    bound = solution_distance
                    converged = finite and solution_distance <= agent.tolerance
                go = not converged and completed_cycles < max_cycles
                if not converged and not go:
                    measure = (
                        "a distance between iterates"
                        if step_rule_decides
                        else "an implied distance to the fixed point"
                    )
                    warn(
                        f"solve_agent stopped at its max_cycles of {max_cycles} "
                        f"with {measure} of {bound}, above the tolerance of "
                        f"{agent.tolerance}: the solution has not converged. "
                        "Set a larger max_cycles to keep iterating."
                    )
            else:  # Assume solution does not converge after only one cycle
                solution_distance = 100.0
                go = True
        else:
            cycles_left += -1
            go = cycles_left > 0

        # Update the "last period solution"
        solution_prev = solution_last
        solution_last = solution_now
        completed_cycles += 1

        # Display progress if requested
        if verbose:
            t_now = time()
            if infinite_horizon:
                print(
                    "Finished cycle #"
                    + str(completed_cycles)
                    + " in "
                    + "{:.6f}".format(t_now - t_last)
                    + " seconds, solution distance = "
                    + str(solution_distance)
                )
            else:
                print(
                    "Finished cycle #"
                    + str(completed_cycles)
                    + " of "
                    + str(agent.cycles)
                    + " in "
                    + str(t_now - t_last)
                    + " seconds."
                )
            t_last = t_now

    # Record the last cycle if horizon is infinite (solution is still empty!)
    if infinite_horizon:
        solution = (
            solution_cycle  # PseudoTerminal=False impossible for infinite horizon
        )
        if getattr(agent, "report_convergence", False) and solution_prev is not None:
            # Where convergence stands: the global figures the stopping rule
            # used, and whatever the model adds (the targets, the knots nearest
            # them and the last step there). Attached to the agent and to the
            # solution, printed under verbose.
            if len(distance_history) >= 2 and np.isnan(contraction_rate):
                recent = distance_history[-4:]
                ratios = [
                    recent[i] / recent[i - 1]
                    for i in range(1, len(recent))
                    if recent[i - 1] > 0.0
                ]
                contraction_rate = max(ratios) if ratios else np.nan
            implied_distance = _implied_distance(solution_distance, contraction_rate)
            report = {
                "cycles": getattr(agent, "completed_cycles", completed_cycles),
                "stopping_rule": stopping_rule,
                "tolerance": agent.tolerance,
                "last_step": solution_distance,
                "contraction_rate": contraction_rate,
                "implied_distance": implied_distance,
            }
            if implied_distance is None:
                report["implied_distance_note"] = (
                    "not available: the last steps show no contraction"
                )
            if stopping_rule == "contraction" and step_rule_decides:
                report["stopping_note"] = (
                    "stopped on the step rule: the last steps show no contraction"
                )
            report.update(
                agent.convergence_report_hook(solution[0], solution_prev, report)
            )
            agent.convergence_report = report
            try:
                solution[0].convergence_report = report
            except AttributeError:
                pass
            if verbose:
                print("Convergence report: " + _format_convergence_report(report))

    # Fill in the periods before to_t, which were not solved, if requested
    if to_t is not None and pad_back is not None:
        solution = [pad_back] * to_t + solution

    return solution


def _implied_distance(step, rate):
    """
    The distance to the fixed point that a contraction at the per-cycle rate
    implies after the given step, step * rate / (1 - rate). A zero step means
    the fixed point is reached, whatever the rate. When the rate is not below
    one, or not a number, no contraction has been observed and the bound does
    not apply: None.
    """
    if step == 0.0:
        return 0.0
    if np.isfinite(rate) and rate < 1.0:
        return step * rate / (1.0 - rate)
    return None


def _format_convergence_report(report):
    """One line for a convergence report, numbers in short form."""
    parts = []
    for key, value in report.items():
        if isinstance(value, float):
            parts.append(key + "=" + "{:.3g}".format(value))
        else:
            parts.append(key + "=" + str(value))
    return ", ".join(parts)


def _resolve_solve_one_period(agent, k):
    """
    Resolve which single-period solver and argument list apply at period ``k``.

    Returns ``(solve_one_period, these_args)``.  When ``agent.solve_one_period``
    is itself a sequence of solvers (one per period), ``solve_one_period[k]``
    is selected; otherwise the same callable is reused for every period.
    """
    if hasattr(agent.solve_one_period, "__getitem__"):
        solve_one_period = agent.solve_one_period[k]
    else:
        solve_one_period = agent.solve_one_period

    if hasattr(solve_one_period, "solver_args"):
        these_args = solve_one_period.solver_args
    else:
        these_args = get_arg_names(solve_one_period)
    return solve_one_period, these_args


def _cycle_period_indices(T, cycles, to_t=None):
    """
    Return the order in which periods within one cycle should be solved.

    One-shot lifecycle (``cycles == 1``): solve from ``T - 1`` down to ``0``,
    or down to ``to_t`` if it is given.
    Otherwise, which covers both ``cycles == 0`` (infinite horizon) and
    ``cycles > 1`` (a finite sequence experienced more than once): solve
    period ``0`` first, then ``T - 1`` down to ``1``.
    """
    if cycles == 1:
        stop = 0 if to_t is None else to_t
        return range(T - 1, stop - 1, -1)
    return [0] + list(range(T - 1, 0, -1))


def solve_one_cycle(agent, solution_last, from_t, to_t=None):
    """
    Solve one "cycle" of the dynamic model for one agent type.  This function
    iterates over the periods within an agent's cycle, updating the time-varying
    parameters and passing them to the single period solver(s).

    Parameters
    ----------
    agent : AgentType
        The microeconomic AgentType whose dynamic problem is to be solved.
    solution_last : Solution
        A representation of the solution of the period that comes after the
        end of the sequence of one period problems.  This might be the term-
        inal period solution, a "pseudo terminal" solution, or simply the
        solution to the earliest period from the succeeding cycle.
    from_t : int or None
        If not None, indicates which period of the model the solver should start
        from. When used, represents the time index that solution_last is from.
    to_t : int or None
        If not None, the earliest period to solve, so that periods to_t to
        T-1 are solved, where T is from_t if given and the number of periods
        in the cycle otherwise. Must satisfy 0 <= to_t < T. Only used when
        agent.cycles == 1.

    Returns
    -------
    solution_cycle : [Solution]
        A list of one period solutions for one "cycle" of the AgentType's
        microeconomic model.
    """

    use_parameters_obj = hasattr(agent, "parameters") and isinstance(
        agent.parameters, Parameters
    )

    if use_parameters_obj:
        T = agent.parameters._length if from_t is None else from_t
        solve_dict = None
    else:
        # Calculate number of periods per cycle, defaults to 1 if all variables
        # are time invariant.
        if len(agent.time_vary) > 0:
            T = agent.T_cycle if from_t is None else from_t
        else:
            T = 1
        solve_dict = {
            parameter: agent.__dict__[parameter] for parameter in agent.time_inv
        }
        solve_dict.update({parameter: None for parameter in agent.time_vary})

    # Solving back only "to t": to_t must be one of the periods to be solved
    if to_t is not None and not 0 <= to_t < T:
        T_name = "from_t" if from_t is not None else "the number of periods"
        raise ValueError(
            f"to_t must satisfy 0 <= to_t < {T}, where {T} is {T_name}; "
            f"got to_t={to_t}."
        )

    solution_cycle = []
    solution_next = solution_last

    for k in _cycle_period_indices(T, agent.cycles, to_t):
        solve_one_period, these_args = _resolve_solve_one_period(agent, k)

        if use_parameters_obj:
            temp_pars = agent.parameters[k]
            temp_dict = {
                name: solution_next if name == "solution_next" else temp_pars[name]
                for name in these_args
            }
        else:
            for name in agent.time_vary:
                if name in these_args:
                    solve_dict[name] = agent.__dict__[name][k]
            solve_dict["solution_next"] = solution_next
            temp_dict = {name: solve_dict[name] for name in these_args}

        # Solve one period, add it to the solution, and move to the next period.
        solution_t = solve_one_period(**temp_dict)
        solution_cycle.insert(0, solution_t)
        solution_next = solution_t

    return solution_cycle


def make_one_period_oo_solver(solver_class):
    """
    Returns a function that solves a single period consumption-saving
    problem.
    Parameters
    ----------
    solver_class : Solver
        A class of Solver to be used.
    -------
    solver_function : function
        A function for solving one period of a problem.
    """

    def one_period_solver(**kwds):
        solver = solver_class(**kwds)

        # not ideal; better if this is defined in all Solver classes
        if hasattr(solver, "prepare_to_solve"):
            solver.prepare_to_solve()

        solution_now = solver.solve()
        return solution_now

    one_period_solver.solver_class = solver_class
    # This can be revisited once it is possible to export parameters
    one_period_solver.solver_args = get_arg_names(solver_class.__init__)[1:]

    return one_period_solver


# ========================================================================
# ========================================================================


class Market(Model):
    """
    A superclass to represent a central clearinghouse of information.  Used for
    dynamic general equilibrium models to solve the "macroeconomic" model as a
    layer on top of the "microeconomic" models of one or more AgentTypes.

    Parameters
    ----------
    agents : [AgentType]
        A list of all the AgentTypes in this market.
    sow_vars : [string]
        Names of variables generated by the "aggregate market process" that should
        be "sown" to the agents in the market.  Aggregate state, etc.
    reap_vars : [string]
        Names of variables to be collected ("reaped") from agents in the market
        to be used in the "aggregate market process".
    const_vars : [string]
        Names of attributes of the Market instance that are used in the "aggregate
        market process" but do not come from agents-- they are constant or simply
        parameters inherent to the process.
    track_vars : [string]
        Names of variables generated by the "aggregate market process" that should
        be tracked as a "history" so that a new dynamic rule can be calculated.
        This is often a subset of sow_vars.
    dyn_vars : [string]
        Names of variables that constitute a "dynamic rule".
    mill_rule : function
        A function that takes inputs named in reap_vars and returns a tuple the
        same size and order as sow_vars.  The "aggregate market process" that
        transforms individual agent actions/states/data into aggregate data to
        be sent back to agents.
    calc_dynamics : function
        A function that takes inputs named in track_vars and returns an object
        with attributes named in dyn_vars.  Looks at histories of aggregate
        variables and generates a new "dynamic rule" for agents to believe and
        act on.
    act_T : int
        The number of times that the "aggregate market process" should be run
        in order to generate a history of aggregate variables.
    tolerance: float
        Minimum acceptable distance between "dynamic rules" to consider the
        Market solution process converged.  Distance is a user-defined metric.
    max_loops : int, optional
        The most loops that solve() makes, converged or not (default 1000).
        If it stops there with the distance between the last two dynamic
        rules at or above tolerance, it warns.
    """

    def __init__(
        self,
        agents=None,
        sow_vars=None,
        reap_vars=None,
        const_vars=None,
        track_vars=None,
        dyn_vars=None,
        mill_rule=None,
        calc_dynamics=None,
        distributions=None,
        act_T=1000,
        tolerance=0.000001,
        seed=0,
        **kwds,
    ):
        super().__init__()
        self.agents = agents if agents is not None else list()  # NOQA

        self.reap_vars = reap_vars if reap_vars is not None else list()  # NOQA
        self.reap_state = {var: [] for var in self.reap_vars}

        self.sow_vars = sow_vars if sow_vars is not None else list()  # NOQA
        # dictionaries for tracking initial and current values
        # of the sow variables.
        self.sow_init = {var: None for var in self.sow_vars}
        self.sow_state = {var: None for var in self.sow_vars}

        const_vars = const_vars if const_vars is not None else list()  # NOQA
        self.const_vars = {var: None for var in const_vars}

        self.track_vars = track_vars if track_vars is not None else list()  # NOQA
        self.dyn_vars = dyn_vars if dyn_vars is not None else list()  # NOQA
        self.distributions = distributions if distributions is not None else list()  # NOQA

        if mill_rule is not None:  # To prevent overwriting of method-based mill_rules
            self.mill_rule = mill_rule
        if calc_dynamics is not None:  # Ditto for calc_dynamics
            self.calc_dynamics = calc_dynamics
        self.act_T = act_T  # NOQA
        self.tolerance = tolerance  # NOQA
        self.seed = seed
        self.max_loops = 1000  # NOQA
        self.history = {}
        self.assign_parameters(**kwds)
        self.RNG = np.random.default_rng(self.seed)

        self.print_parallel_error_once = True
        # Print the error associated with calling the parallel method
        # "solve_agents" one time. If set to false, the error will never
        # print. See "solve_agents" for why this prints once or never.

    def give_agent_params(self, construct=True):
        """
        Distribute relevant market-level parameters to each AgentType in self.agents
        by having them call their get_market_params method.

        Parameters
        ----------
        construct : bool, optional
            Whether agents should run their construct method after fetching market
            data (default True).

        Returns
        -------
        None
        """
        for agent in self.agents:
            agent.get_market_params(self, construct)

    def solve_agents(self):
        """
        Solves the microeconomic problem for all AgentTypes in this market.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        try:
            multi_thread_commands(self.agents, ["solve()"])
        except Exception as err:
            if self.print_parallel_error_once:
                # Set flag to False so this is only printed once.
                self.print_parallel_error_once = False
                print(
                    "**** WARNING: could not execute multi_thread_commands in HARK.core.Market.solve_agents() ",
                    "so using the serial version instead. This will likely be slower. "
                    "The multi_thread_commands() functions failed with the following error:",
                    "\n",
                    sys.exc_info()[0],
                    ":",
                    err,
                )  # sys.exc_info()[0])
            multi_thread_commands_fake(self.agents, ["solve()"])

    def solve(self):
        """
        "Solves" the market by finding a "dynamic rule" that governs the aggregate
        market state such that when agents believe in these dynamics, their actions
        collectively generate the same dynamic rule.

        It stops when the distance between the last two dynamic rules falls
        below tolerance, or after max_loops loops. It stores the final rule in
        dynamics, the distance between the last two rules in dynamics_distance
        (NaN after a single loop, which has nothing to compare), and the number
        of loops in completed_loops. If it stops with that distance not below
        tolerance, at max_loops or on a NaN distance (which no comparison with
        tolerance passes, so the loop ends there), it warns that the rule has
        not converged.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        go = True
        max_loops = self.max_loops  # Failsafe against infinite solution loop
        completed_loops = 0
        old_dynamics = None

        while go:  # Loop until the dynamic process converges or we hit the loop cap
            self.solve_agents()  # Solve each AgentType's micro problem
            self.make_history()  # "Run" the model while tracking aggregate variables
            new_dynamics = self.update_dynamics()  # Find a new aggregate dynamic rule

            # Check to see if the dynamic rule has converged (if this is not the first loop)
            if completed_loops > 0:
                distance = new_dynamics.distance(old_dynamics)
            else:
                distance = 1000000.0

            # Move to the next loop if the terminal conditions are not met
            old_dynamics = new_dynamics
            completed_loops += 1
            go = distance >= self.tolerance and completed_loops < max_loops

        self.dynamics = new_dynamics  # Store the final dynamic rule in self
        self.dynamics_distance = distance if completed_loops > 1 else np.nan
        self.completed_loops = completed_loops
        # True where max_loops binds unconverged, and on a NaN distance, which
        # ends the loop because NaN >= tolerance is False
        if completed_loops > 1 and not distance < self.tolerance:
            if np.isnan(distance):
                cause = "a NaN distance between the last two dynamic rules"
            else:
                cause = (
                    f"a distance of {distance} between the last two dynamic "
                    f"rules, not below the tolerance of {self.tolerance}"
                )
            warn(
                f"Market.solve stopped after {completed_loops} loops, with a "
                f"max_loops of {max_loops}, at {cause}: the dynamic rule has "
                "not converged."
            )

    def reap(self):
        """
        Collects attributes named in reap_vars from each AgentType in the market,
        storing them in respectively named attributes of self.

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        for var in self.reap_state:
            harvest = []

            for agent in self.agents:
                # TODO: generalized variable lookup across namespaces
                if var in agent.state_now:
                    # or state_now ??
                    harvest.append(agent.state_now[var])

            self.reap_state[var] = harvest

    def sow(self):
        """
        Distributes attrributes named in sow_vars from self to each AgentType
        in the market, storing them in respectively named attributes.

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        for sow_var in self.sow_state:
            for this_type in self.agents:
                if sow_var in this_type.state_now:
                    this_type.state_now[sow_var] = self.sow_state[sow_var]
                if sow_var in this_type.shocks:
                    this_type.shocks[sow_var] = self.sow_state[sow_var]
                else:
                    setattr(this_type, sow_var, self.sow_state[sow_var])

    def mill(self):
        """
        Processes the variables collected from agents using the function mill_rule,
        storing the results in attributes named in aggr_sow.

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        # Make a dictionary of inputs for the mill_rule
        mill_dict = copy(self.reap_state)
        mill_dict.update(self.const_vars)

        # Run the mill_rule and store its output in self
        product = self.mill_rule(**mill_dict)

        for i, sow_var in enumerate(self.sow_state):
            self.sow_state[sow_var] = product[i]

    def cultivate(self):
        """
        Has each AgentType in agents perform their market_action method, using
        variables sown from the market (and maybe also "private" variables).
        The market_action method should store new results in attributes named in
        reap_vars to be reaped later.

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        for this_type in self.agents:
            this_type.market_action()

    def reset(self):
        """
        Reset the state of the market (attributes in sow_vars, etc) to some
        user-defined initial state, and erase the histories of tracked variables.
        Also resets the internal RNG so that draws can be reproduced.

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        # Reset internal RNG and distributions
        for name in self.distributions:
            if not hasattr(self, name):
                continue
            dstn = getattr(self, name)
            if isinstance(dstn, list):
                for D in dstn:
                    D.reset()
            else:
                dstn.reset()

        # Reset the history of tracked variables
        self.history = {var_name: [] for var_name in self.track_vars}

        # Set the sow variables to their initial levels
        for var_name in self.sow_state:
            self.sow_state[var_name] = self.sow_init[var_name]

        # Reset each AgentType in the market
        for this_type in self.agents:
            this_type.reset()

    def store(self):
        """
        Record the current value of each variable X named in track_vars in an
        dictionary field named history[X].

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        for var_name in self.track_vars:
            if var_name in self.sow_state:
                value_now = self.sow_state[var_name]
            elif var_name in self.reap_state:
                value_now = self.reap_state[var_name]
            elif var_name in self.const_vars:
                value_now = self.const_vars[var_name]
            else:
                value_now = getattr(self, var_name)

            self.history[var_name].append(value_now)

    def make_history(self):
        """
        Runs a loop of sow-->cultivate-->reap-->mill act_T times, tracking the
        evolution of variables X named in track_vars in dictionary fields
        history[X].

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        self.reset()  # Initialize the state of the market
        for t in range(self.act_T):
            self.sow()  # Distribute aggregated information/state to agents
            self.cultivate()  # Agents take action
            self.reap()  # Collect individual data from agents
            self.mill()  # Process individual data into aggregate data
            self.store()  # Record variables of interest

    def update_dynamics(self):
        """
        Calculates a new "aggregate dynamic rule" using the history of variables
        named in track_vars, and distributes this rule to AgentTypes in agents.

        Parameters
        ----------
        none

        Returns
        -------
        dynamics : instance
            The new "aggregate dynamic rule" that agents believe in and act on.
            Should have attributes named in dyn_vars.
        """
        # Make a dictionary of inputs for the dynamics calculator
        arg_names = list(get_arg_names(self.calc_dynamics))
        if "self" in arg_names:
            arg_names.remove("self")
        update_dict = {}
        for name in arg_names:
            update_dict[name] = (
                self.history[name] if name in self.track_vars else getattr(self, name)
            )
        # Calculate a new dynamic rule and distribute it to the agents in agent_list
        dynamics = self.calc_dynamics(**update_dict)  # User-defined dynamics calculator
        for var_name in self.dyn_vars:
            this_obj = getattr(dynamics, var_name)
            for this_type in self.agents:
                setattr(this_type, var_name, this_obj)
        return dynamics


def distribute_params(agent, param_name, param_count, distribution):
    """
    Distributes heterogeneous values of one parameter to the AgentTypes in self.agents.
    Parameters
    ----------
    agent: AgentType
        An agent to clone.
    param_name : string
        Name of the parameter to be assigned.
    param_count : int
        Number of different values the parameter will take on.
    distribution : Distribution
        A 1-D distribution.

    Returns
    -------
    agent_set : [AgentType]
        A list of param_count agents, ex ante heterogeneous with
        respect to param_name. The AgentCount of the original
        will be split between the agents of the returned
        list in proportion to the given distribution.
    """
    param_dist = distribution.discretize(N=param_count)

    agent_set = [deepcopy(agent) for i in range(param_count)]

    for j in range(param_count):
        agent_set[j].assign_parameters(
            **{"AgentCount": int(agent.AgentCount * param_dist.pmv[j])}
        )
        agent_set[j].assign_parameters(**{param_name: param_dist.atoms[0, j]})

    return agent_set


@dataclass
class AgentPopulation:
    """
    A class for representing a population of ex-ante heterogeneous agents.
    """

    agent_type: AgentType  # type of agent in the population
    parameters: dict  # dictionary of parameters
    seed: int = 0  # random seed
    time_var: List[str] = field(init=False)
    time_inv: List[str] = field(init=False)
    distributed_params: List[str] = field(init=False)
    agent_type_count: Optional[int] = field(init=False)
    term_age: Optional[int] = field(init=False)
    continuous_distributions: Dict[str, Distribution] = field(init=False)
    discrete_distributions: Dict[str, Distribution] = field(init=False)
    population_parameters: List[Dict[str, Union[List[float], float]]] = field(
        init=False
    )
    agents: List[AgentType] = field(init=False)
    agent_database: pd.DataFrame = field(init=False)
    solution: List[Any] = field(init=False)

    def __post_init__(self):
        """
        Initialize the population of agents, determine distributed parameters,
        and infer `agent_type_count` and `term_age`.
        """
        # create a dummy agent and obtain its time-varying
        # and time-invariant attributes
        dummy_agent = self.agent_type()
        self.time_var = dummy_agent.time_vary
        self.time_inv = dummy_agent.time_inv

        # create list of distributed parameters
        # these are parameters that differ across agents
        self.distributed_params = [
            key
            for key, param in self.parameters.items()
            if (isinstance(param, list) and isinstance(param[0], list))
            or isinstance(param, Distribution)
            or (isinstance(param, DataArray) and param.dims[0] == "agent")
        ]

        self.__infer_counts__()

        self.print_parallel_error_once = True
        # Print warning once if parallel simulation fails

    def __infer_counts__(self):
        """
        Infer `agent_type_count` and `term_age` from the parameters.
        If parameters include a `Distribution` type, a list of lists,
        or a `DataArray` with `agent` as the first dimension, then
        the AgentPopulation contains ex-ante heterogenous agents.
        """

        # infer agent_type_count from distributed parameters
        agent_type_count = 1
        for key in self.distributed_params:
            param = self.parameters[key]
            if isinstance(param, Distribution):
                agent_type_count = None
                warn(
                    "Cannot infer agent_type_count from a Distribution. "
                    "Please provide approximation parameters."
                )
                break
            elif isinstance(param, list):
                agent_type_count = max(agent_type_count, len(param))
            elif isinstance(param, DataArray) and param.dims[0] == "agent":
                agent_type_count = max(agent_type_count, param.shape[0])

        self.agent_type_count = agent_type_count

        # infer term_age from all parameters
        term_age = 1
        for param in self.parameters.values():
            if isinstance(param, Distribution):
                term_age = None
                warn(
                    "Cannot infer term_age from a Distribution. "
                    "Please provide approximation parameters."
                )
                break
            elif isinstance(param, list) and isinstance(param[0], list):
                term_age = max(term_age, len(param[0]))
            elif isinstance(param, DataArray) and param.dims[-1] == "age":
                term_age = max(term_age, param.shape[-1])

        self.term_age = term_age

    def approx_distributions(self, approx_params: dict):
        """
        Approximate continuous distributions with discrete ones. If the initial
        parameters include a `Distribution` type, then the AgentPopulation is
        not ready to solve, and stands for an abstract population. To solve the
        AgentPopulation, we need discretization parameters for each continuous
        distribution. This method approximates the continuous distributions with
        discrete ones, and updates the parameters dictionary.
        """
        self.continuous_distributions = {}
        self.discrete_distributions = {}

        for key, args in approx_params.items():
            param = self.parameters[key]
            if key in self.distributed_params and isinstance(param, Distribution):
                self.continuous_distributions[key] = param
                self.discrete_distributions[key] = param.discretize(**args)
            else:
                raise ValueError(
                    f"Warning: parameter {key} is not a Distribution found "
                    f"in agent type {self.agent_type}"
                )

        if len(self.discrete_distributions) > 1:
            joint_dist = combine_indep_dstns(*self.discrete_distributions.values())
        else:
            joint_dist = list(self.discrete_distributions.values())[0]

        for i, key in enumerate(self.discrete_distributions):
            self.parameters[key] = DataArray(joint_dist.atoms[i], dims=("agent"))

        self.__infer_counts__()

    @staticmethod
    def _slice_list_param(param, agent):
        """
        Slice a list parameter for one agent.

        If ``param`` is a list of lists, return the sub-list for ``agent``;
        otherwise return ``param`` unchanged (treated as shared across agents
        or as a per-period series that is not agent-specific).
        """
        if isinstance(param[0], list):
            return param[agent]
        return param

    _UNHANDLED = object()

    @classmethod
    def _slice_dataarray_param(cls, param, agent):
        """
        Slice an ``xarray.DataArray`` parameter for one agent.

        Dispatches on the leading dimension: ``"agent"`` returns the agent's
        slice (as a list when an ``"age"`` axis is present, otherwise as a
        scalar); ``"age"`` returns the shared per-period list. Returns the
        ``_UNHANDLED`` sentinel if the layout is unrecognized.

        The sentinel is returned rather than ``None`` because ``.item()`` on an
        object-dtype array legitimately yields ``None``; conflating the two
        would silently drop a parameter whose value really is ``None``.
        """
        if param.dims[0] == "agent":
            if len(param.dims) > 1 and param.dims[-1] == "age":
                return param[agent].values.tolist()
            return param[agent].item()
        if param.dims[0] == "age":
            return param.values.tolist()
        return cls._UNHANDLED

    def _extract_param_for_agent(self, key, param, agent):
        """
        Return this agent's view of ``param``, dispatched by classification.

        Returns the sentinel ``_UNHANDLED`` for parameter values whose type or
        ``DataArray`` layout is not recognized in the relevant branch. The
        caller omits those keys, and warns once per key only for keys it
        classified as ``time_var``; the ``time_inv`` and unclassified branches
        drop the key silently, which is what the paragraph below is about.

        For the ``time_inv`` and unclassified branches this matches the
        pre-refactor behaviour, which assigned inside each ``elif`` and so left
        an unrecognized value unassigned. The ``time_var`` branch differs
        deliberately: the original assigned a shared local unconditionally
        after its ``if``/``elif`` chain, so an unrecognized value either raised
        ``UnboundLocalError`` or silently reused the value computed for a
        previous key. Omitting the key is a deliberate change from that.
        """
        if key in self.time_var:
            # Parameters that vary over time must be expanded to length term_age.
            if isinstance(param, (int, float)):
                return [param] * self.term_age
            if isinstance(param, list):
                return self._slice_list_param(param, agent)
            if isinstance(param, DataArray):
                return self._slice_dataarray_param(param, agent)
            return self._UNHANDLED

        if key in self.time_inv:
            if isinstance(param, (int, float)):
                return param
            if isinstance(param, list):
                return self._slice_list_param(param, agent)
            if isinstance(param, DataArray) and param.dims[0] == "agent":
                return param[agent].item()
            return self._UNHANDLED

        # Unclassified: infer from the value structure.
        if isinstance(param, (int, float)):
            return param  # assume time inv
        if isinstance(param, list):
            return self._slice_list_param(param, agent)
        if isinstance(param, DataArray):
            return self._slice_dataarray_param(param, agent)
        return self._UNHANDLED

    def __parse_parameters__(self) -> None:
        """
        Creates distributed dictionaries of parameters for each ex-ante
        heterogeneous agent in the parameterized population. The parameters
        are stored in a list of dictionaries, where each dictionary contains
        the parameters for one agent. Expands parameters that vary over time
        to a list of length `term_age`.
        """
        population_parameters = []
        dropped_keys = set()
        for agent in range(self.agent_type_count):
            agent_parameters = {}
            for key, param in self.parameters.items():
                value = self._extract_param_for_agent(key, param, agent)
                if value is self._UNHANDLED:
                    dropped_keys.add(key)
                else:
                    agent_parameters[key] = value
            population_parameters.append(agent_parameters)

        # Warn only for time_var, the one branch whose behaviour changed. The
        # time_inv and unclassified branches always omitted unhandled keys
        # silently, and warning on those would flag unchanged behaviour and
        # bury the case that matters in noise.
        for key in sorted(dropped_keys):
            if key in self.time_var:
                warn(
                    f"Parameter '{key}' was declared time-varying, but its "
                    f"type ({type(self.parameters[key]).__name__}) or "
                    "DataArray layout is not supported; it was omitted from "
                    "every agent's parameter dictionary."
                )

        self.population_parameters = population_parameters

    def create_distributed_agents(self):
        """
        Parses the parameters dictionary and creates a list of agents with the
        appropriate parameters. Also sets the seed for each agent.
        """

        self.__parse_parameters__()

        rng = np.random.default_rng(self.seed)

        self.agents = [
            self.agent_type(seed=rng.integers(0, 2**31 - 1), **agent_dict)
            for agent_dict in self.population_parameters
        ]

    def create_database(self):
        """
        Optionally creates a pandas DataFrame with the parameters for each agent.
        """
        database = pd.DataFrame(self.population_parameters)
        database["agents"] = self.agents

        self.agent_database = database

    def solve(self):
        """
        Solves each agent of the population serially.
        """

        # see Market class for an example of how to solve distributed agents in parallel

        for agent in self.agents:
            agent.solve()

    def unpack_solutions(self):
        """
        Unpacks the solutions of each agent into an attribute of the population.
        """
        self.solution = [agent.solution for agent in self.agents]

    def initialize_sim(self):
        """
        Initializes the simulation for each agent.
        """
        for agent in self.agents:
            agent.initialize_sim()

    def simulate(self, num_jobs=None):
        """
        Simulates each agent of the population.

        Parameters
        ----------
        num_jobs : int, optional
            Number of parallel jobs to use. Defaults to using all available
            cores when ``None``. Falls back to serial execution if parallel
            processing fails.
        """
        try:
            multi_thread_commands(self.agents, ["simulate()"], num_jobs)
        except Exception as err:
            if getattr(self, "print_parallel_error_once", False):
                self.print_parallel_error_once = False
                print(
                    "**** WARNING: could not execute multi_thread_commands in HARK.core.AgentPopulation.simulate() ",
                    "so using the serial version instead. This will likely be slower. ",
                    "The multi_thread_commands() function failed with the following error:\n",
                    sys.exc_info()[0],
                    ":",
                    err,
                )
            multi_thread_commands_fake(self.agents, ["simulate()"], num_jobs)

    def __iter__(self):
        """
        Allows for iteration over the agents in the population.
        """
        return iter(self.agents)

    def __getitem__(self, idx):
        """
        Allows for indexing into the population.
        """
        return self.agents[idx]


###############################################################################


def multi_thread_commands_fake(
    agent_list: List, command_list: List, num_jobs=None
) -> None:
    """
    Executes the list of commands in command_list for each AgentType in agent_list
    in an ordinary, single-threaded loop.  Each command should be a method of
    that AgentType subclass.  This function exists so as to easily disable
    multithreading, as it uses the same syntax as multi_thread_commands.

    Parameters
    ----------
    agent_list : [AgentType]
        A list of instances of AgentType on which the commands will be run.
    command_list : [string]
        A list of commands to run for each AgentType.
    num_jobs : None
        Dummy input to match syntax of multi_thread_commands.  Does nothing.

    Returns
    -------
    none
    """
    for agent in agent_list:
        for command in command_list:
            # Can pass method names with or without parentheses
            if command[-2:] == "()":
                getattr(agent, command[:-2])()
            else:
                getattr(agent, command)()


def multi_thread_commands(agent_list: List, command_list: List, num_jobs=None) -> None:
    """
    Executes the list of commands in command_list for each AgentType in agent_list
    using a multithreaded system. Each command should be a method of that AgentType subclass.

    Parameters
    ----------
    agent_list : [AgentType]
        A list of instances of AgentType on which the commands will be run.
    command_list : [string]
        A list of commands to run for each AgentType in agent_list.

    Returns
    -------
    None
    """
    if len(agent_list) == 1:
        multi_thread_commands_fake(agent_list, command_list)
        return None

    # Default number of parallel jobs is the smaller of number of AgentTypes in
    # the input and the number of available cores.
    if num_jobs is None:
        num_jobs = min(len(agent_list), multiprocessing.cpu_count())

    # Send each command in command_list to each of the types in agent_list to be run
    agent_list_out = Parallel(n_jobs=num_jobs)(
        delayed(run_commands)(*args)
        for args in zip(agent_list, len(agent_list) * [command_list])
    )

    # Replace the original types with the output from the parallel call
    for j in range(len(agent_list)):
        agent_list[j] = agent_list_out[j]


def run_commands(agent: Any, command_list: List) -> Any:
    """
    Executes each command in command_list on a given AgentType.  The commands
    should be methods of that AgentType's subclass.

    Parameters
    ----------
    agent : AgentType
        An instance of AgentType on which the commands will be run.
    command_list : [string]
        A list of commands that the agent should run, as methods.

    Returns
    -------
    agent : AgentType
        The same AgentType instance passed as input, after running the commands.
    """
    for command in command_list:
        # Can pass method names with or without parentheses
        if command[-2:] == "()":
            getattr(agent, command[:-2])()
        else:
            getattr(agent, command)()
    return agent
