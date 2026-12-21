# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

from typing import Iterable, Optional
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from qiskit_ibm_runtime import (
    IBMBackend,
    NoiseLearnerV3,
    RuntimeJobV2 as RuntimeJob,
)
from qiskit_ibm_runtime.executor_estimator import Estimator
from qiskit_ibm_runtime.executor_noise_learner import (
    NoiseLearnerV3 as ClientNoiseLearnerV3,
)
from qiskit_ibm_runtime.options_models import EstimatorOptions, NoiseLearnerV3Options
from qiskit.circuit import CircuitInstruction
from qiskit.primitives import PrimitiveResult
from qiskit.quantum_info import PauliLindbladMap

from .mirror_pub import MirrorPubOptions


def submit_mirror_test(
    backend: IBMBackend,
    num_gates: int = 4986,
    num_qubits: int = 100,
    theta: float = 0,
    path: Optional[tuple[int, ...]] = None,
    path_strategy: str = "eplg_chain",
    noise_model: Optional[
        Iterable[tuple[CircuitInstruction, PauliLindbladMap]]
    ] = None,
    execution_path: Optional[str] = None,
    client_side_noise_learner: bool = False,
) -> RuntimeJob:
    """
    Constructs a mirror circuit test based upon a 1D Ising model simulation. The 1D model
    is executed on a line of qubits. The particular line can be selected automatically by
    passing `num_qubits` along with a `path_strategy`, or manually by specifying a `path`
    as a list of edges (q_i, q_j) in the connectivity graph of the backend. `num_gates`
    will control the number of distinct time-steps in the Trotter evolution of the model.
    The `theta` parameter controls the rotation angle of the layer of 1Q gates inserted
    between the 2Q gate layers. Non-zero values of `theta` will ensure entanglement growth
    in successive time steps.

    If no `noise_model` is given, the layers of the benchmark circuit are first learned with
    a `NoiseLearnerV3` job, and this function blocks until that job completes before
    submitting the Estimator job. You can avoid re-learning noise models by passing in an
    already learned `noise_model` from a prior `NoiseLearnerV3` execution.

    Args:
        backend: the IBM backend to submit the benchmark to.
        num_gates: proxy for number of Trotter time steps in the 1D Ising model circuit.
        num_qubits: determines the width of the benchmark circuit.
        theta: Controls rotation angle of 1Q gates in Trotter step. Non-zero values will
            spread entanglement.
        path: a list of edges (q_i, q_j) in the connectivity graph of the backend that
            defines the 1D chain of the Ising model
        path_strategy: one of "eplg_chain", "vf2_optimal", or None. "eplg_chain" will use
            the same chain as found by the EPLG benchmark. "vf2_optimal" will choose a
            chain using the same heuristics as the vf2 layout pass in Qiskit (also known
            as "mapomatic"). A value of None will simply select an appropriate length chain
            from the longest possible chain on the device.
        noise_model: (layer, PauliLindbladMap) pairs from a prior NoiseLearnerV3 job on
            the same layers as used in the benchmark circuit, e.g.
            `list(zip(layers, learner_result.to_pauli_lindblad_maps()))`.
        execution_path: A value to pass to the experimental "execution_path" option of the
            Estimator.
        client_side_noise_learner: if True and no `noise_model` is given, learn the
            noise with the experimental client-side `NoiseLearnerV3`, which also runs on fake backends but requires
            the optional `qiskit-noise-learning` package.

    Returns:
        A RuntimeJob corresopnding to the Estimator query of the benchmark.
    """
    pub_options = MirrorPubOptions()
    pub_options.num_qubits = num_qubits
    pub_options.target_num_2q_gates = num_gates
    pub_options.theta = theta
    if path is not None:
        pub_options.path = path
        pub_options.path_strategy = None
    else:
        pub_options.path_strategy = path_strategy

    pubs = pub_options.get_pubs(backend)

    options = EstimatorOptions()
    # turn on T-REX and ZNE
    options.resilience_level = 2

    # dynamical decoupling
    options.dynamical_decoupling.enable = True
    options.dynamical_decoupling.sequence_type = "XpXm"

    # twirling
    options.twirling.enable_gates = True
    options.twirling.num_randomizations = 1000
    options.twirling.shots_per_randomization = 64

    # PEA
    options.resilience.zne.amplifier = "pea"
    options.resilience.zne.noise_factors = [1, 1.6, 1.9, 2.8]

    # experimental options
    options.experimental = {"execution": {"fast_parametric_update": True}}
    if execution_path:
        options.experimental["execution_path"] = execution_path

    estimator = Estimator(backend, options=options)

    # PEA needs an explicitly learned noise model for each unique layer
    if noise_model is None:
        layers = estimator.find_unique_layers(pubs)
        learner_options = NoiseLearnerV3Options(
            shots_per_randomization=64,
            num_randomizations=50,
            layer_pair_depths=[0, 6, 16, 32, 64],
        )
        learner_class = (
            ClientNoiseLearnerV3 if client_side_noise_learner else NoiseLearnerV3
        )
        learner = learner_class(backend, options=learner_options)
        learner_result = learner.run(layers).result()
        noise_model = zip(layers, learner_result.to_pauli_lindblad_maps())
    estimator.options.resilience.layer_noise_model = noise_model

    return estimator.run(pubs)


def analyze_mirror_result(
    result: PrimitiveResult, accuracy_threshold: float = 0.1, make_plots: bool = False
):
    """
    Analyze the outcome of a mirror test job. Pass the `PrimitiveResult` object produced
    by `job.result()` from the job generated by `submit_mirror_test`. This method will
    calculate statistics of the distribution of errors from the ideal expectation values.
    When `make_plots=True`, will plot the CDF of the errors.
    """
    assert len(result) == 1, "Expected a length 1 PrimitiveResult"
    evs = result[0].data.evs
    evs_shape = evs.shape
    # we expect a shape of the form (1, 1, N)
    assert len(evs_shape) == 3, "Failed data shape check"
    assert evs_shape[0] == 1, "Failed data shape check"
    assert evs_shape[1] == 1, "Failed data shape check"

    evs = evs.flatten()
    N = len(evs)
    ev_errors = np.abs(1 - evs)
    ev_errors.sort()

    median_error = np.median(ev_errors)
    mean_error = np.average(ev_errors)
    print(f"Median error: {median_error}")
    print(f"Mean error: {mean_error}")

    # find fraction within the accuracy threshold of the ideal value
    fraction = np.sum(ev_errors <= accuracy_threshold) / N
    print(
        f"Fraction within {int(accuracy_threshold * 100)}% of ideal value: {fraction}"
    )

    if make_plots:
        ev_cdf = stats.ecdf(ev_errors)
        xpts = np.logspace(-3, 0, 101)
        plt.semilogx(xpts, ev_cdf.cdf.evaluate(xpts))
        plt.xlabel(r"$|\left< Z_i \right> - Exact|$")
        plt.xlim((xpts[0], xpts[-1]))
        plt.ylabel("Fraction of observables")
        plt.grid()

    return median_error, mean_error, fraction
