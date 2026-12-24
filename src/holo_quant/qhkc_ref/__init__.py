"""qhkc_ref -- independent reference implementations for QHKC-sim v3 (stage B).

This package must NOT import ``holo_quant.qhkc_sim``, ``holo_quant.qhkc`` or ``holo_quant.holographic``
(enforced by tests/test_qhkc_ref.py). It contains:

* ``spec``             -- neutral scenario format (JSON; explicit complex matrices, no named operators);
* ``scenarios``        -- builders of the 14 stage-B scenario groups in that format;
* ``engine_qutip``     -- R1: QuTiP 5 (mesolve, Qobj.ptrace, expand_operator, concurrence, entropy_mutual);
* ``engine_dilation``  -- R2: own NumPy/SciPy engine in a different formalism (purifications, Stinespring
                          pointer dilation of every operation, Schroedinger / GKSL ODE in column-major form,
                          partial trace as a Gram matrix of the reshaped purification);
* ``engine_trajectories`` -- R2-MC: quantum-jump unravelling (stochastic check of the open-system parts);
* ``compare``          -- engine-agnostic comparison of results.
"""
