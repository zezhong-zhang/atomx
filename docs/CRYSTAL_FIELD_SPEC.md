# Crystal-Field Track Spec (opened 2026-10-01)

## Current one-body interface

For opposite-parity mixing, request `include_odd=True` (4f–5d ranks 1, 3 and 5).
The default retains the earlier even ranks. With B-spline orbitals extending
across ligand radii use `point_charge_matrix(orbs, bsp, spinors, charges, site,
include_odd=True)`. This directly integrates both sides of each charge in
bohr and returns a complex Hermitian matrix in Hartree in the requested
spinor order. The spherical term is excluded by default. Set
`include_monopole=True` only if the same spherical potential is absent
from the central model. A charge on the site is excluded in either case.
The radial-free interior expansion below requires the full orbital support
inside the nearest ligand. Its rank coefficients cannot encode penetration.

For supplied Wybourne coefficients, `crystal_field_matrix(cf, spinors)`
looks up each distinct label in the operator. The real sparse CI channel
supports cross-kappa elements and rejects imaginary values before casting.
Retain both parities and all coupled magnetic substates when constructing
the space. Use the dense complex matrix for [single-electron chiroptics](branch_physics/chiroptical.md).
See [analytic radial and CI checks](../tests/test_point_charge_matrix.py) and
[Ce observables and experimental limits](branch_physics/ce.md).

## ORCA ligand fields

The [file adapter](../src/atomx/providers/orca_adapter.py) reads individual
spin-free d or f blocks. It does not run ORCA. Check the program version,
termination, active orbitals and convergence in the full output first.
For example, a fixed-orbital CAS-CI run can also print a CASSCF table.

```python
from pathlib import Path
from atomx.providers.orca_adapter import parse_orca_ailft_matrix, ligand_field_to_jj

text = Path("cecl6_d.out").read_text()
h, method = parse_orca_ailft_matrix(text, shell="d", method="NEVPT2")
h_jj, labels = ligand_field_to_jj(h, l=2)
```

Use `shell="f"` and `l=3` for a seven-orbital block. The parser selects the
last matching header. ORCA 7.0.0 CASSCF and NEVPT2 tables use Hartree.
Numeric tables use zero-based indices and an explicit energy unit. Both
paths return Hartree. Geometry readers return Å, and
`orca_point_charges_bohr` converts both site and ligand positions to bohr.

Rows of T store ket coefficients `T[a,m] = <m|a>`. The real-to-spherical
operator transformation is `T.T @ h @ T.conj()`. T includes the ORCA signs
on both f harmonics with |m| = 3. The second transform couples orbital and
spin projections using Clebsch–Gordan coefficients. Match the returned
`(kappa, 2m_j)` labels before adding the block to a Hamiltonian. Include SOC
once. For an independently supplied shell centroid, first subtract
`trace(h)/len(h)` from the diagonal. Two independently fitted blocks alone
do not establish a common energy zero or the odd-parity matrix elements.

The [ORCA regression tests](../tests/test_orca_adapter.py) use fixed-orbital
and orbital-optimized CeCl₆³⁻ calculations at approximately 2.778 Å with DKH2, SARC-DKH-TZVP on Ce,
DKH-def2-TZVP on Cl and CPCM acetonitrile. O5 and O6 compare a scalar
spin-orbit constant added to each imported block with the corresponding
ORCA QDPT doublets. The optimized 5d job stopped on the energy criterion
with a gradient norm of 4.32e-4 above the 2.50e-4 threshold. Use it only as
a test of the printed tables and the scalar SOC approximation.
O7 reconstructs the relative phases independently from
the printed LF-SOC X, Y and Z matrices and probes all 31 off-diagonal
orbital pairs. A reflection of the sine harmonics can preserve the energy
spectrum while changing these signed matrix elements.

The [CeCl₆ benchmark](../scripts/cecl6_l1_l2_l3_benchmark.py) runs with
`uv run --extra dev python scripts/cecl6_l1_l2_l3_benchmark.py`. It compares
ideal octahedra at two distances. L1 integrates the angular point-charge
potential across ligand radii. L2 uses embedded PySCF RHF virtual orbitals
of the closed-shell dianion to estimate a centroid and a cubic 5d splitting,
then uses the same basis transform as the ORCA importer. L3 divides the
lowest 5d lifetime by a scalar Ce d weight. The script reports vacuum rates
for a single initial substate with independently optimized DF valence
orbitals. See the [Ce model limits](branch_physics/ce.md). These estimates
do not establish solution lifetimes, absolute excitation energies or CPL signs.

## Historical initial gates

First gated increment GREEN (20/20 `tests/test_crystal_field.py`):
operator module complete, assembler m-resolved channel wired
(python + numba serial + numba parallel), all physics gates passing.

## Convention

V_CF = Σ_{k,q} B^q_k · r^k · C^q_k(r̂),  C^q_k = √(4π/(2k+1)) Y_{kq}

- **B_kq are radial-free Wybourne A_kq expressed in cm⁻¹** (1 au =
  219474.63 cm⁻¹); ⟨r^k⟩ in bohr^k is applied inside the operator on
  the workspace Gauss grid (`rpow_grid`).  NOT Stevens parameters.
- Values may be complex (general sites).  Hermiticity requires
  B_{k,−q} = (−1)^q B*_{kq}.  CI wiring needs REAL elements — complex
  site sets must first go through a tesseral (real) representation
  (FOLLOW-UP, see below).
- Provenance: B_kq are INPUTS (DFT-IAM decomposition, literature,
  `point_charge_bkq` for validation).  The module never invents them.
- Element: ⟨nκ_a m_a|V|nκ_b m_b⟩ = Σ_k B^{q=m_a−m_b}_k · ⟨r^k⟩ ·
  (−1)^{j_a−m_a} (j_a k j_b; −m_a q m_b) ⟨κ_a‖C^k‖κ_b⟩ with
  `reduced_cl_j2` (GRASP/FAC phase — the jj `reduced_C_jj` differs by
  (−1)^{j_a+j_b+k}, harmless in two-vertex CI products, WRONG for
  one-body operators).

## Assembler channel (`one_body_m_delta`)

The CF q≠0 terms MIX m within a kappa; q=0 terms are m-diagonal but
m-DEPENDENT.  Neither the base one-body value (m-blind, keyed
(n,κ)) nor `one_body_delta` (m-blind dict) can carry them.  The new
channel: callable (ia, ic) over spinor indices, all spinor partners
INCLUDING a == c (diagonal additions), emitted as a separate
pass in `_assemble_reference` and as phase-1a' tables + a second
one-body walk in both numba kernels.  Empty tables → zero cost when
unused.

## Gates (all in tests/test_crystal_field.py)

- **G1** radial k=0 == 1 (pins the P=rR measure convention)
- **G2** Hermiticity cf(ia,ib) == conj(cf(ib,ia)) under Hermitian B sets
- **G3** per-subshell trace of CF diagonal == 0 ∀k>0 (C^k traceless)
- **G4** digit-exact vs INDEPENDENT path: CG-built spinor spherical
  harmonics + vectorised angular quadrature (no 3j of the operator
  route) — 9 (κ_a,κ_b,k,q) combinations over all m.  This gate caught:
  the reduced_C_jj phase (q=0 diagonals), the B/q disconnection (G2 sign
  flips), and its own quadrature conjugation bug (Y_{l,−m}=(−1)^m Y*)
- **G5** python/numba element-identical; H Hermitian; spectrum moves

## Bugs caught by the gates (do not reintroduce)

1. `reduced_C_jj` (Grant jj) phase in a one-body context (see above).
2. B-lookup disconnected from the tensor component: the angular
   machinery derives q from m_a − m_b; the B sum MUST be keyed by that
   same q (`if kq != q: continue`).
3. An m_a ≠ m_c-only mixing channel silently drops all q=0 CF shifts.

## Follow-ups

1. **Tesseral real-B conversion** for general low-symmetry sites (needed
   before any real-lattice CI run; axial/cubic sets are already real).
2. ~~point_charge_bkq validation~~ DONE in the review round (G7 axial
   closed form + G7c sympy digit check); a full direct-potential 3D
   quadrature cross-check remains optional depth.
3. ~~Off-diagonal n~~ ENABLED in the review round (G6).
4. **Eu CF anchor protocol**: free-ion anchors calibrated empirically
   (CI_MBPT_SIGMA2_SPEC verdict), CF from DFT-IAM or literature B_kq,
   splitting checked against NIST crystal-field levels.

## External review round (2026-10-01, kimi-for-coding, FIX-FIRST → fixed)

Per the new workflow (proposals get an external-model critique from
physics/numerics/code angles before shipping), the committed module was
reviewed; verdict FIX-FIRST with 10 ranked issues.  Tier-1 fixes
applied same day (24/24 gates green):

1. **point_charge_bkq electron sign** — V_electron = −φ: overall minus
   added (splittings were hole-like/inverted).  Now gated: axial unit
   charge gives exactly A_k^0 = −q/R^{k+1} (G7).
2. **Y_{k,−q} conjugation** — the old branch kept a factorial ratio AND
   skipped the conjugate (two errors cancelling in A^q_k by accident);
   the review-driven "fix" first kept the ratio — magnitude-wrong;
   correct relation is Y_{k,−q} = (−1)^q conj(Y_{k,q}) with NO ratio.
   Y is now module-level `_Y_kq`, digit-validated against sympy
   assoc_legendre (G7c).
3. **r<R guard** — `r_inside` is now a REQUIRED argument; charges inside
   the shell raise instead of silently producing divergent B.
4. **Cross-n same-kappa elements ENABLED** (were silently zeroed —
   wrong Hamiltonian for any CI with 4f+5f; the "two-body relaxation"
   deferral rationale was bogus for a one-body operator).  Gated (G6).
5. **Build-time B validation** — q range hard-checked; Hermiticity
   partner check warns (default) or raises (strict) — non-Hermitian
   input no longer flows silently into H.  Gated (G7b); the
   point-charge output now feeds a strict build as an end-to-end test.
6. **Single-quadrature normalisation** — norm now = rpow(k=0) on the
   same Gauss grid (was: Gauss-grid radial ÷ external _norm_sq = two
   quadrature rules dividing; also removes the private import).
7. **Unit hazard documented** — literature Wybourne B_kq INCLUDE
   ⟨r^k⟩; here B are radial-free A_kq: divide ⟨r^k⟩ out first.

Honesty note: the earlier "python + numba serial + numba parallel wired"
claim overstates — the parallel kernel (n≥2000) m-channel segment has
NO test coverage below the trigger (Be M=0 sectors cap ~1.4k dets; DF
refuses unbound 6s/6d).  It is a structural mirror of the gated serial
path; the first Eu-scale CF run must include a python-vs-numba
spot-check.

Remaining from the review (scheduled, not blocking):
- tesseral (real) B representation for low-symmetry sites — the
  complex capability has no CI consumer until this lands (float() of
  complex raises by design).
- h1m table: per-group CSR instead of global sorted keys + binary
  search (a small-table design tax, not a bottleneck).
- phase-1a' should skip frozen-core pairs using the existing `frozen`
  set; cf() should pre-group bkq by q (O(1) lookup).
- lru_cache closures hold the workspace with no clear() API.
- library-level adapter from build_cf_operator to the assembler channel
  (the only glue today is test-local; KeyError→0.0 adapters must
  fail loud).
- layering: r^k moments belong in the MAT/basis layer, not here.

## Review-claim audit (2026-10-02): cross-j coupling is PRESENT

The external review claimed "the assembler omits cross-j couplings."
Live probe (4f1 Ce-like, M=1): the one_body_m_delta channel partners
by KAPPA group only, and the assembled CF block connects
det[(4f7/2,m)] <-> det[(4f5/2,m)] with -0.001 Ha off-diagonal for a
B20=5000 cm^-1 field (k=2 parity 3+2+3 even; angular handles
kappa_a != kappa_b via the 3j chain). 24/24 CF gates green with the
cross-j path exercised. Claim REFUTED on the live path.  The
remaining honest scope note: the m-channel acts on electrons OCCUPIED
in the reference — CF on closed-core electrons (which would mix M
sectors of the core) is not represented; for 4f^n ions with a frozen
[Xe] core this is the standard and intended approximation.
