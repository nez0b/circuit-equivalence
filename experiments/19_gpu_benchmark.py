"""GPU-Accelerated MPS Verification Benchmark

Compares MPS gate application and overlap performance across backends:
  - object    : Pure Python/numpy (CPU baseline)
  - cuda      : PyTorch on GPU (NVIDIA L40S)
  - cuquantum : cuTensorNet via cuquantum.tensornet (GPU, cuTensorNet optimized)

Environment:
  - 2x NVIDIA L40S GPUs (CUDA 12.4)
  - conda quimb env: quimb 1.12.1, torch 2.6.0+cu124, cuquantum 26.01.0

Usage:
    conda run -n quimb python experiments/19_gpu_benchmark.py

Performance Notes (measured 2026-02-20):
  - Gate application uses 'auto-mps' mode (SWAP-based for non-adjacent gates)
  - auto-mps does many small local SVDs — NOT GPU-friendly at small χ
  - At χ=64: cuda backend is SLOWER than object (~1.3x slowdown due to kernel overhead)
  - GPU benefits are only expected at χ>=512 where SVD matrices are large enough
  - P6 at χ=64: ~32 min (object) vs ~40 min (cuda) per MPS build
  - P6 at χ=512: estimated 80-100 hrs (impractical) due to O(χ³) SVD scaling

Actual speedups (χ=64, L40S):
  - cuda (PyTorch GPU):   0.75x (25% SLOWER than object)
  - cuquantum (cuTN):    ~0.6x (estimated, not tested due to ASCII subscript limit)
"""

import sys
import os
import time
import warnings

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qiskit import QuantumCircuit

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CIRCUITS = {
    'P6': 'P6_low_hill.qasm',      # 60q, 2084 gates — baseline
    'P9': 'P9_grand_summit.qasm',  # 56q, 3884 gates — large
}

BACKENDS_TO_TEST = ['object', 'cuda']

# Bond dimension for benchmarking.
# NOTE: χ=512 would take 80-100 hrs per MPS build (O(χ³) SVD scaling).
# Use χ=64 for practical benchmarking (each MPS build takes ~32-40 min).
# The GPU provides no speedup at χ=64 (SVD too small to amortize kernel overhead).
CHI = 64

# Run self-overlap (qc vs qc) — expected fidelity: 1.0 for all backends
# (mps_fidelity normalizes by norms, so F=1.0 even with heavy truncation)
SELF_OVERLAP_ONLY = True


def check_gpu_memory():
    """Report current GPU memory usage."""
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            reserved = torch.cuda.memory_reserved(0) / 1024**3
            print(f"    GPU memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
    except ImportError:
        pass


def check_backend_available(backend: str) -> bool:
    """Return True if the backend can be loaded, False otherwise."""
    if backend == 'object':
        return True
    elif backend == 'cuda':
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    elif backend == 'cuquantum':
        try:
            from cuquantum.tensornet import contract  # noqa: F401
            import cupy  # noqa: F401
            return True
        except ImportError:
            return False
    elif backend == 'torch':
        try:
            import torch  # noqa: F401
            return True
        except ImportError:
            return False
    return False


def benchmark_backend(qc, backend: str, chi: int, label: str) -> dict:
    """Run MPS self-overlap for one backend and return timing + fidelity."""
    from experiments.lib.autoray_config import configure_autoray

    print(f"\n  [{label}] backend={backend!r}, χ={chi}")

    # Re-configure autoray for this specific backend
    configure_autoray(backend=backend, force=True, verbose=True)

    # GPU memory before
    check_gpu_memory()

    t_start = time.perf_counter()

    try:
        # Import AFTER configuring autoray (lazy import avoids stale closure)
        from experiments.lib.mps_verification import qiskit_to_mps, mps_fidelity

        print(f"    Building MPS (circuit 1)...")
        t_mps1 = time.perf_counter()
        mps1 = qiskit_to_mps(qc, max_bond=chi, backend=backend)
        t_mps1 = time.perf_counter() - t_mps1

        print(f"    Building MPS (circuit 2)...")
        t_mps2 = time.perf_counter()
        mps2 = qiskit_to_mps(qc, max_bond=chi, backend=backend)
        t_mps2 = time.perf_counter() - t_mps2

        print(f"    Computing overlap...")
        t_overlap = time.perf_counter()
        fidelity = mps_fidelity(mps1, mps2)
        t_overlap = time.perf_counter() - t_overlap

        elapsed = time.perf_counter() - t_start

        # GPU memory after
        check_gpu_memory()

        print(f"    Fidelity  : {fidelity:.10f}")
        print(f"    Time      : {elapsed:.1f}s  (MPS1: {t_mps1:.1f}s, MPS2: {t_mps2:.1f}s, overlap: {t_overlap:.1f}s)")

        return {
            'backend': backend,
            'circuit': label,
            'fidelity': fidelity,
            'elapsed': elapsed,
            't_mps1': t_mps1,
            't_mps2': t_mps2,
            't_overlap': t_overlap,
            'success': True,
            'error': None,
        }

    except Exception as e:
        elapsed = time.perf_counter() - t_start
        print(f"    ERROR after {elapsed:.1f}s: {e}")
        import traceback
        traceback.print_exc()
        return {
            'backend': backend,
            'circuit': label,
            'fidelity': None,
            'elapsed': elapsed,
            't_mps1': None,
            't_mps2': None,
            't_overlap': None,
            'success': False,
            'error': str(e),
        }


def print_summary(results: list):
    """Print a formatted comparison table."""
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)

    # Group by circuit
    circuits = {}
    for r in results:
        circuits.setdefault(r['circuit'], []).append(r)

    for circuit, runs in circuits.items():
        print(f"\nCircuit: {circuit}")
        print(f"  {'Backend':<12} {'Fidelity':>14} {'Time (s)':>10} {'Speedup':>10}")
        print(f"  {'-'*12} {'-'*14} {'-'*10} {'-'*10}")

        # Find baseline (object)
        baseline = next((r for r in runs if r['backend'] == 'object' and r['success']), None)
        baseline_t = baseline['elapsed'] if baseline else None

        for r in runs:
            if r['success']:
                fid_str = f"{r['fidelity']:.10f}"
                t_str = f"{r['elapsed']:.1f}"
                if baseline_t and r['backend'] != 'object':
                    speedup = f"{baseline_t / r['elapsed']:.2f}x"
                elif r['backend'] == 'object':
                    speedup = "1.00x (baseline)"
                else:
                    speedup = "N/A"
            else:
                fid_str = "ERROR"
                t_str = f"{r['elapsed']:.1f}"
                speedup = "N/A"

            print(f"  {r['backend']:<12} {fid_str:>14} {t_str:>10} {speedup:>10}")

    print("\n" + "=" * 70)

    # Cross-backend consistency check
    print("\nCross-backend consistency (|F_x - F_object|):")
    for circuit, runs in circuits.items():
        baseline = next((r for r in runs if r['backend'] == 'object' and r['success']), None)
        if not baseline:
            continue
        f_ref = baseline['fidelity']
        for r in runs:
            if r['backend'] == 'object' or not r['success']:
                continue
            delta = abs(r['fidelity'] - f_ref)
            status = "✓" if delta < 1e-6 else "⚠"
            print(f"  {status} {circuit} {r['backend']}: |ΔF| = {delta:.2e}")


def main():
    print("=" * 70)
    print("GPU/cuTensorNet MPS Verification Benchmark")
    print("=" * 70)

    # Print environment info
    print("\nEnvironment:")
    try:
        import torch
        print(f"  PyTorch    : {torch.__version__}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}       : {torch.cuda.get_device_name(i)}")
        else:
            print("  CUDA       : not available")
    except ImportError:
        print("  PyTorch    : not installed")

    try:
        import cuquantum
        print(f"  cuquantum  : {cuquantum.__version__}")
    except ImportError:
        print("  cuquantum  : not installed")

    try:
        import cupy
        print(f"  cupy       : {cupy.__version__}")
    except ImportError:
        print("  cupy       : not installed")

    try:
        import quimb
        print(f"  quimb      : {quimb.__version__}")
    except ImportError:
        print("  quimb      : not installed")

    print(f"\nBond dimension χ = {CHI}")
    print(f"Backends: {BACKENDS_TO_TEST}")

    results = []

    # Load circuits once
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

    # Run benchmarks
    for circuit_name, qc in circuit_objects.items():
        print(f"\n{'='*60}")
        print(f"Benchmarking: {circuit_name}")
        print(f"{'='*60}")

        for backend in BACKENDS_TO_TEST:
            if not check_backend_available(backend):
                print(f"\n  [{circuit_name}] backend={backend!r}: SKIPPED (not available)")
                results.append({
                    'backend': backend,
                    'circuit': circuit_name,
                    'fidelity': None,
                    'elapsed': 0,
                    't_mps1': None,
                    't_mps2': None,
                    't_overlap': None,
                    'success': False,
                    'error': 'Not available in this environment',
                })
                continue

            result = benchmark_backend(qc, backend, CHI, circuit_name)
            results.append(result)

    # Print summary table
    print_summary(results)

    # Sanity check: self-overlap should be 1.0
    print("\nSanity check (self-overlap must be 1.0):")
    all_ok = True
    for r in results:
        if r['success'] and r['fidelity'] is not None:
            ok = abs(r['fidelity'] - 1.0) < 1e-6
            status = "✓ PASS" if ok else "✗ FAIL"
            print(f"  {status}  {r['circuit']}/{r['backend']}: F={r['fidelity']:.10f}")
            if not ok:
                all_ok = False

    if all_ok:
        print("\n✓ All self-overlap checks PASSED")
    else:
        print("\n⚠ Some self-overlap checks FAILED — investigate!")

    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
