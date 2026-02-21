"""cuTensorNet MPS Verification Benchmark

Benchmarks pure cuTensorNet MPS construction and overlap against the quimb+object
baseline from experiment 19.

Approach:
  - cuTensorNet NetworkState API: builds MPS by contracting the full circuit as a
    tensor network on GPU. No SWAP chains, no quimb overhead.
  - Handles non-adjacent gates natively (e.g., CZ(0,46) in P6).
  - Uses gesvdj (Jacobi SVD) which is GPU-efficient even at small bond dimensions.

Expected result:
  - cuTensorNet should be significantly faster than quimb+object (~32 min for P6)
  - Self-overlap fidelity must be 1.0 (sanity check)

Environment:
  - NVIDIA L40S GPU (CUDA 12.4)
  - conda quimb env: cuquantum 26.01.0, cupy 13.6.0

Usage:
    conda run -n quimb python experiments/20_cutensornet_benchmark.py

Reference timings (quimb+object, χ=64, from experiment 19):
  - P6 (60q, 2084 gates): ~32 min per MPS build
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qiskit import QuantumCircuit

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CIRCUITS = {
    'P6': 'P6_low_hill.qasm',      # 60q, 2084 gates — baseline for timing comparison
}

# Bond dimension. χ=64 matches experiment 19 for direct comparison.
CHI = 64

# ---------------------------------------------------------------------------
# GPU memory helper
# ---------------------------------------------------------------------------

def report_gpu_memory(label: str = ""):
    """Print current GPU memory usage via cupy."""
    try:
        import cupy as cp
        mempool = cp.get_default_memory_pool()
        used_gb = mempool.used_bytes() / 1024**3
        total_gb = mempool.total_bytes() / 1024**3
        dev = cp.cuda.Device(0)
        free_b, total_b = dev.mem_info
        free_gb = free_b / 1024**3
        total_dev_gb = total_b / 1024**3
        tag = f"[{label}] " if label else ""
        print(f"  {tag}GPU memory: cupy pool {used_gb:.2f}/{total_dev_gb:.2f} GB, "
              f"device free {free_gb:.2f} GB")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("cuTensorNet MPS Verification Benchmark (experiment 20)")
    print("=" * 70)

    # --- Environment info ---
    print("\nEnvironment:")
    try:
        import cuquantum
        print(f"  cuquantum : {cuquantum.__version__}")
    except ImportError:
        print("  cuquantum : NOT INSTALLED — cannot run benchmark")
        print("  Install: conda install -c nvidia cuquantum")
        sys.exit(1)

    try:
        import cupy as cp
        print(f"  cupy      : {cp.__version__}")
        n_gpus = cp.cuda.runtime.getDeviceCount()
        for i in range(n_gpus):
            cp.cuda.Device(i).use()
            props = cp.cuda.runtime.getDeviceProperties(i)
            print(f"  GPU {i}      : {props['name'].decode()}")
    except Exception as e:
        print(f"  cupy      : ERROR — {e}")
        sys.exit(1)

    try:
        from cuquantum.tensornet.experimental import NetworkState, MPSConfig  # noqa: F401
        print("  NetworkState: available")
    except ImportError as e:
        print(f"  NetworkState: NOT AVAILABLE — {e}")
        print("  Need cuquantum >= 26.01.0 with experimental NetworkState API")
        sys.exit(1)

    print(f"\nBond dimension χ = {CHI}")

    # --- Load circuits ---
    circuit_objects = {}
    for name, qasm_file in CIRCUITS.items():
        if not os.path.exists(qasm_file):
            print(f"\nWARNING: {qasm_file} not found, skipping {name}")
            continue
        print(f"\nLoading {name} ({qasm_file})...")
        qc = QuantumCircuit.from_qasm_file(qasm_file)
        print(f"  {qc.num_qubits}q, {qc.size()} gates")
        circuit_objects[name] = qc

    if not circuit_objects:
        print("ERROR: No circuits found. Run from project root directory.")
        sys.exit(1)

    from experiments.lib.cutensornet_verification import (
        cutensornet_build_mps,
        cutensornet_mps_overlap,
        cutensornet_overlap_fidelity,
    )

    results = []

    for circuit_name, qc in circuit_objects.items():
        print(f"\n{'='*60}")
        print(f"Benchmarking: {circuit_name}")
        print(f"{'='*60}")

        report_gpu_memory("before")

        t_start = time.perf_counter()
        try:
            # --- Build MPS 1 ---
            print(f"\n  Building MPS 1 (cuTN, χ={CHI})...")
            t_mps1_start = time.perf_counter()
            mps1 = cutensornet_build_mps(qc, max_bond=CHI)
            t_mps1 = time.perf_counter() - t_mps1_start
            print(f"  MPS 1 done: {t_mps1:.1f}s")

            # Report actual bond dimensions achieved
            print(f"  Tensor shapes: {[t.shape for t in mps1[:3]]} ... {mps1[-1].shape}")
            max_chi_achieved = max(
                (t.shape[-1] if i < len(mps1)-1 else t.shape[0])
                for i, t in enumerate(mps1)
            )
            print(f"  Max bond dimension achieved: {max_chi_achieved} (requested {CHI})")

            report_gpu_memory("after MPS 1")

            # --- Build MPS 2 (same circuit for self-overlap) ---
            print(f"\n  Building MPS 2 (cuTN, χ={CHI})...")
            t_mps2_start = time.perf_counter()
            mps2 = cutensornet_build_mps(qc, max_bond=CHI)
            t_mps2 = time.perf_counter() - t_mps2_start
            print(f"  MPS 2 done: {t_mps2:.1f}s")

            report_gpu_memory("after MPS 2")

            # --- Compute overlaps ---
            print(f"\n  Computing overlaps...")
            t_overlap_start = time.perf_counter()
            overlap_12 = cutensornet_mps_overlap(mps1, mps2)
            norm1 = cutensornet_mps_overlap(mps1, mps1)
            norm2 = cutensornet_mps_overlap(mps2, mps2)
            t_overlap = time.perf_counter() - t_overlap_start

            fidelity = abs(overlap_12) ** 2 / (abs(norm1) * abs(norm2))
            t_total = time.perf_counter() - t_start

            print(f"  Overlap done: {t_overlap:.1f}s")
            print(f"  overlap_12 = {overlap_12:.8f}")
            print(f"  norm1      = {norm1:.8f}")
            print(f"  norm2      = {norm2:.8f}")
            print(f"  Fidelity   = {float(fidelity):.10f}")
            print(f"  Total time = {t_total:.1f}s")

            self_overlap_ok = abs(float(fidelity) - 1.0) < 1e-6
            print(f"  Self-overlap: {'✓ PASS' if self_overlap_ok else '✗ FAIL'}")

            results.append({
                'circuit': circuit_name,
                'fidelity': float(fidelity),
                'elapsed': t_total,
                't_mps1': t_mps1,
                't_mps2': t_mps2,
                't_overlap': t_overlap,
                'max_chi': max_chi_achieved,
                'success': True,
                'error': None,
            })

        except Exception as e:
            t_total = time.perf_counter() - t_start
            print(f"\n  ERROR after {t_total:.1f}s: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'circuit': circuit_name,
                'fidelity': None,
                'elapsed': t_total,
                't_mps1': None,
                't_mps2': None,
                't_overlap': None,
                'max_chi': None,
                'success': False,
                'error': str(e),
            })

        report_gpu_memory("final")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"\n{'Circuit':<8} {'χ':>6} {'Fidelity':>14} {'MPS1(s)':>10} "
          f"{'MPS2(s)':>10} {'Overlap(s)':>12} {'Total(s)':>10} {'vs quimb':>10}")
    print(f"{'-'*8} {'-'*6} {'-'*14} {'-'*10} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")

    # Reference timings from experiment 19 (quimb+object, χ=64)
    quimb_ref = {'P6': 32 * 60}  # seconds

    for r in results:
        if r['success']:
            ref = quimb_ref.get(r['circuit'])
            speedup = f"{ref / r['elapsed']:.1f}x" if ref else "N/A"
            print(f"{r['circuit']:<8} {CHI:>6} {r['fidelity']:>14.10f} "
                  f"{r['t_mps1']:>10.1f} {r['t_mps2']:>10.1f} "
                  f"{r['t_overlap']:>12.1f} {r['elapsed']:>10.1f} {speedup:>10}")
        else:
            print(f"{r['circuit']:<8} {CHI:>6} {'ERROR':>14} "
                  f"{'N/A':>10} {'N/A':>10} {'N/A':>12} {r['elapsed']:>10.1f} {'N/A':>10}")

    print("\n  Reference (quimb+object, χ=64): P6 ~1920s (~32 min) per MPS build")

    # Sanity checks
    print("\nSanity checks:")
    all_ok = True
    for r in results:
        if r['success']:
            ok = abs(r['fidelity'] - 1.0) < 1e-6
            status = "✓ PASS" if ok else "✗ FAIL"
            print(f"  {status}  {r['circuit']} self-overlap: F = {r['fidelity']:.10f}")
            if not ok:
                all_ok = False
        else:
            print(f"  ✗ FAIL  {r['circuit']}: {r['error']}")
            all_ok = False

    if all_ok and results:
        print("\n✓ All checks PASSED")
    elif results:
        print("\n⚠ Some checks FAILED — investigate!")
    else:
        print("\n⚠ No results to check")

    return 0 if (all_ok and results) else 1


if __name__ == '__main__':
    sys.exit(main())
