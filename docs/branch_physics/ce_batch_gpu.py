"""CeO16 bridge for independent stationary SCF states with resident D2 factors."""

from contextlib import nullcontext
from time import perf_counter

from atomx.numerics.df_scf import ScalarDF
from atomx.providers.pyscf_df import from_pyscf_df
from docs.branch_physics import ce_batch, ce_field_fast


class Factors(ScalarDF):
    """Same basis and full density contract as ce_field_fast.Factors.

    The SCF and final uncompressed AO audit continue to run in ce_mutual.
    The caller can submit one full density per geometry to Factors.batch
    at each step. Unconverged geometries retain separate DIIS histories.
    """

    def __init__(self, host, frame, pool, *, device="cuda", lock=None):
        start = perf_counter()
        ce_field_fast._decompose(host.mol, frame)
        factors = from_pyscf_df(host.with_df, max_bytes=5 * 2**30)
        rotation, labels, error = ce_batch._rotation(host.with_df.auxmol)
        ready = perf_counter()
        with lock if lock is not None else nullcontext():
            super().__init__(factors, frame, rotation, labels, device=device)
        self.pool = pool
        self.report = dict(
            rotation_error=error,
            device_rotation_error=self.rotation_error,
            df_forbidden=self.df_forbidden,
            factor_bytes=self.factor_bytes,
            basis_id=self.basis_id,
            estimate_bytes=self.estimate_bytes,
            auxiliary_s=ready - start,
            orbital_s=perf_counter() - ready,
            device=str(self.device),
        )
