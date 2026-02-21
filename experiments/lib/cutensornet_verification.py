"""Pure cuTensorNet MPS Verification

Builds MPS states and computes fidelity using NVIDIA cuTensorNet's NetworkState API,
bypassing quimb entirely. This avoids the SWAP-chain bottleneck in quimb's auto-mps
mode for non-adjacent 2-qubit gates (e.g., CZ(0,46) in P6).

Key Advantages over quimb+autoray approach:
- No SWAP chains: cuTN handles non-adjacent gates natively via tensor network contraction
- GPU-native: uses gesvdj (Jacobi SVD) on GPU, efficient even at small bond dimensions
- Avoids OOM: cuTN manages workspace automatically within available GPU memory
- No Unicode encoding errors: completely independent of cotengra/opt_einsum

Requirements:
- cuquantum >= 26.01.0 (conda install -c nvidia cuquantum)
- cupy >= 13.0.0 (conda install -c conda-forge cupy)
- CUDA 12.x

Usage:
    from experiments.lib.cutensornet_verification import cutensornet_overlap_fidelity

    fidelity = cutensornet_overlap_fidelity(qc1, qc2, max_bond=64)

References:
- cuTensorNet NetworkState API: https://docs.nvidia.com/cuda/cuquantum/latest/python/api/generated/cuquantum.tensornet.NetworkState.html
- Plan: experiments/lib/cutensornet_verification.py
"""

import time
from typing import Optional


def cutensornet_build_mps(
    qc,
    max_bond: int = 64,
    dtype: str = 'complex128',
    abs_cutoff: float = 1e-10,
    algorithm: str = 'gesvdj',
    device_id: int = 0,
) -> list:
    """Build MPS via cuTensorNet NetworkState (no quimb, no SWAP chains).

    Uses cuTensorNet's native circuit-to-MPS contraction, which represents all gates
    as tensors in a network and contracts directly into MPS form using GPU SVD.
    Non-adjacent gates (e.g., CZ(0,46) in P6) are handled natively — no SWAP chains.

    Args:
        qc: Qiskit QuantumCircuit
        max_bond: Maximum bond dimension χ (truncation threshold)
        dtype: Numerical precision ('complex128' or 'complex64')
        abs_cutoff: Absolute singular value cutoff for truncation
        algorithm: SVD algorithm ('gesvdj' = Jacobi, 'gesvd' = QR-based)
        device_id: CUDA device index

    Returns:
        List of cupy arrays in pkn order (open boundary conditions):
          mps[0]:    shape (2, χ)      — first site (k=physical, n=right bond)
          mps[i]:    shape (χ, 2, χ)  — middle sites (p=left bond, k=physical, n=right bond)
          mps[-1]:   shape (χ, 2)     — last site (p=left bond, k=physical)

    Raises:
        ImportError: If cuquantum or cupy are not installed
        RuntimeError: If cuTensorNet fails to build the MPS
    """
    from cuquantum.tensornet.experimental import NetworkState, MPSConfig

    config = MPSConfig(
        max_extent=max_bond,
        abs_cutoff=abs_cutoff,
        algorithm=algorithm,
    )
    options = {'device_id': device_id}

    state = NetworkState.from_circuit(
        qc,
        dtype=dtype,
        backend='cupy',
        config=config,
        options=options,
    )
    try:
        tensors = state.compute_output_state()
        return list(tensors)
    finally:
        state.free()


def cutensornet_mps_overlap(mps1: list, mps2: list) -> complex:
    """Compute <mps2|mps1> for MPS in pkn format (cupy arrays).

    Uses transfer matrix contraction: iterates site by site, maintaining a
    (χ × χ) transfer matrix. Cost: O(n * χ³). Memory: O(χ²).

    MPS tensor index conventions (open boundary):
      Site 0:    A[k, n]      — (physical, right_bond)
      Site i:    A[p, k, n]   — (left_bond, physical, right_bond)
      Site n-1:  A[p, k]      — (left_bond, physical)

    Args:
        mps1: List of cupy arrays (pkn format), ket state |ψ₁⟩
        mps2: List of cupy arrays (pkn format), bra state ⟨ψ₂|

    Returns:
        Complex scalar ⟨ψ₂|ψ₁⟩
    """
    import cupy as cp

    n = len(mps1)
    assert n == len(mps2), f"MPS length mismatch: {n} vs {len(mps2)}"
    assert n >= 2, "MPS must have at least 2 sites"

    # Site 0: tensors are (k, n_bond) — no left bond
    # Build transfer matrix T[a, b] = sum_k A0[k, a] * conj(B0[k, b])
    A0 = mps1[0]   # (k, χ_right)
    B0 = mps2[0]   # (k, χ_right)
    T = cp.einsum('ka, kb -> ab', A0, B0.conj())  # (χ, χ)

    # Sites 1..n-2: tensors are (p_bond, k, n_bond)
    # T[c, d] = sum_{a,b,k} T[a,b] * A[a,k,c] * conj(B[b,k,d])
    for i in range(1, n - 1):
        Ai = mps1[i]   # (χ_left, k, χ_right)
        Bi = mps2[i]   # (χ_left, k, χ_right)
        T = cp.einsum('ab, akc, bkd -> cd', T, Ai, Bi.conj())

    # Last site: tensors are (p_bond, k) — no right bond
    # overlap = sum_{a,b,k} T[a,b] * A[-1][a,k] * conj(B[-1][b,k])
    Al = mps1[-1]   # (χ_left, k)
    Bl = mps2[-1]   # (χ_left, k)
    overlap = cp.einsum('ab, ak, bk ->', T, Al, Bl.conj())

    return complex(overlap)


def cutensornet_overlap_fidelity(
    qc1,
    qc2,
    label: str = "",
    max_bond: int = 64,
    abs_cutoff: float = 1e-10,
    algorithm: str = 'gesvdj',
    device_id: int = 0,
) -> Optional[float]:
    """Compute MPS fidelity |⟨ψ₁|ψ₂⟩|² using pure cuTensorNet.

    Builds MPS for both circuits and computes the normalized overlap fidelity:
        F = |⟨ψ₁|ψ₂⟩|² / (⟨ψ₁|ψ₁⟩ · ⟨ψ₂|ψ₂⟩)

    This matches the signature of mps_overlap_fidelity() in mps_verification.py
    for easy drop-in comparison.

    Args:
        qc1: First Qiskit QuantumCircuit
        qc2: Second Qiskit QuantumCircuit
        label: Optional label for print output
        max_bond: Maximum bond dimension χ
        abs_cutoff: Absolute singular value cutoff
        algorithm: SVD algorithm ('gesvdj' recommended)
        device_id: CUDA device index

    Returns:
        Fidelity as float in [0, 1], or None if an error occurred.
    """
    prefix = f"[{label}] " if label else ""

    try:
        import cupy as cp

        # Build MPS for circuit 1
        print(f"  {prefix}Building MPS 1...")
        t0 = time.perf_counter()
        mps1 = cutensornet_build_mps(
            qc1, max_bond=max_bond, abs_cutoff=abs_cutoff,
            algorithm=algorithm, device_id=device_id,
        )
        t1 = time.perf_counter()
        print(f"  {prefix}  MPS 1 done in {t1-t0:.1f}s")

        # Build MPS for circuit 2
        print(f"  {prefix}Building MPS 2...")
        mps2 = cutensornet_build_mps(
            qc2, max_bond=max_bond, abs_cutoff=abs_cutoff,
            algorithm=algorithm, device_id=device_id,
        )
        t2 = time.perf_counter()
        print(f"  {prefix}  MPS 2 done in {t2-t1:.1f}s")

        # Compute overlaps
        print(f"  {prefix}Computing overlaps...")
        overlap_12 = cutensornet_mps_overlap(mps1, mps2)
        norm1 = cutensornet_mps_overlap(mps1, mps1)
        norm2 = cutensornet_mps_overlap(mps2, mps2)
        t3 = time.perf_counter()
        print(f"  {prefix}  Overlaps done in {t3-t2:.1f}s")

        # Normalized fidelity
        fidelity = abs(overlap_12) ** 2 / (abs(norm1) * abs(norm2))

        print(f"  {prefix}cuTN MPS: build={t1-t0:.1f}s + {t2-t1:.1f}s, "
              f"overlap={t3-t2:.1f}s, total={t3-t0:.1f}s")
        print(f"  {prefix}  overlap_12={overlap_12:.6f}, norm1={norm1:.6f}, "
              f"norm2={norm2:.6f}, F={fidelity:.10f}")

        return float(fidelity.real) if hasattr(fidelity, 'real') else float(fidelity)

    except Exception as e:
        import traceback
        print(f"  {prefix}ERROR in cutensornet_overlap_fidelity: {e}")
        traceback.print_exc()
        return None
