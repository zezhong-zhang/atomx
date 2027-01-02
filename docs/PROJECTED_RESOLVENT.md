# Shared-source projected resolvent

`atomx.numerics.projected_resolvent.projected_resolvent` evaluates the
retarded response of a supplied Hermitian operator in a supplied source
space:

\[
M_{ab}(z)=B_a^\dagger(zI-H)^{-1}B_b,\qquad \operatorname{Im}z>0.
\]

It builds one block-Krylov subspace from all columns of `B`, then reuses the
projected operator for every requested energy. The result is the full complex
source-space matrix, so cross-polarization and other coherent source terms are
available to the consuming method. It does not choose the physical states,
construct `H`, generate transition amplitudes, set a metric or energy zero, or
add a screening/self-energy correction.

For an explicit dense or sparse matrix, the solver checks Hermiticity and
measures an anti-Hermitian defect bound `delta >= ||(H - H†)/2||₂`. If
`Im(z) > delta`, it returns an absolute spectral-norm error bound from the
original-system residual:

\[
\|M-\widetilde M\|_2 \le
\|B\|_2\,\|B-(zI-H)\widetilde X\|_2/(\operatorname{Im}z-\delta).
\]

For a matrix-free `LinearOperator`, Hermiticity is checked on deterministic
probes and on the generated subspace. Its bound is therefore conditional on
global Hermiticity, which finite probes cannot certify. If the explicit-matrix
defect is as large as a requested linewidth, the response is returned but the
bound for that energy is infinite. Bounds are algebraic, not interval
estimates of rounding error. The solver evaluates the residual using both
the basis and its full-space image, including projected solve error.

With dimension N, retained rank m, s sources and L energies, main costs
are operator actions on O(m) columns, O(N m²) orthogonalization and
O(L (m³ + N m s + N s²)) for solves and full residuals when s ≤ m.
The main basis and image need O(N m) storage. `max_memory_bytes` checks
an estimate including the output, solver arrays, source factorization
and explicit Hermiticity check before building the basis. It does not
cap process RSS, caller inputs, operator internals or library workspace.

`atomx.embedding.band_bse.exciton_epsilon2_resolvent` is the first consumer.
It computes the Hermitian absorptive polarization tensor from the existing
transition-space BSE Hamiltonian and dipole columns. With the full transition
space retained, it is algebraically equivalent to diagonalization followed by
Lorentzian summation. Its purpose is to reuse the same subspace across
polarizations and energies, and to expose a residual gate when a projected
space is used.

## Physical boundary

This is a numerical method for a fixed operator. It is not a crystal
Hamiltonian, a core-hole BSE, an open-boundary solver, or an experimental
forward model. Applying it to K-edge XAS still requires a source-bound
periodic core-transition space, the consistent electron-hole interaction,
converged Brillouin-zone integration, and the required relativistic AtomX
transition amplitudes. A finite list of Bloch states with an arbitrary width is
not by itself proof of an open continuum.

The engine accepts distinct positive imaginary parts for a fixed Hermitian,
energy-independent `H`. The BSE adapter uses a constant positive retarded
halfwidth in Hartree and already weighted transition-space dipoles. A causal energy-dependent self-energy
requires a separately validated energy-dependent response treatment. It must
not be combined with a second copy of the same loss or electron-hole
interaction.

## Validation and status

The focused tests compare the full projected response with direct complex
linear solves, check source-basis covariance and duplicate channels, and
verify that the reported residual bound covers the direct-solve error for a
truncated projection. The BSE adapter is checked against the same finite
Hamiltonian's direct tensor response.

For example, two polarizations exciting the same state with a relative
phase of i have a nonzero imaginary cross term:

```python
import numpy as np
from atomx.embedding.band_bse import exciton_epsilon2_resolvent

eps, info = exciton_epsilon2_resolvent(
    np.diag([1., 2.]), [[1., 1j], [0., 0.]], [1.], 0.1, 1., max_dimension=2
)
np.testing.assert_allclose(eps[0], np.array([[1, 1j], [-1j, 1]]) / (0.1 * np.pi))
assert info.source_rank == 1
```

Run `pytest tests/test_projected_resolvent.py tests/test_band_bse.py` in
the development environment. Numerical agreement does not establish
material-level accuracy or acceleration. Wide bands at narrow linewidth
can give large errors even when the source space is fully retained.
Compare against direct solves or demand a sufficiently small bound;
do not infer convergence from the number of vectors.
