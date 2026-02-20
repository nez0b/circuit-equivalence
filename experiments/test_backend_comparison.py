"""Backend Performance Comparison for MPS Overlap Verification

Tests different opt_einsum backends (JAX, PyTorch, object) to find the optimal
configuration for MPS overlap fidelity computation.

Goal: Find backend with >5x speedup on P6 (2084 gates) while maintaining F≈1.0

Test Circuits:
- Small (5q, 20 gates): Baseline for kernel overhead
- Medium (10q, 50 gates): Balance of conversion + computation
- P6-subset (60q, 100 gates): Representative of real verification workload
- P6-subset (60q, 200 gates): Stress test for large circuits

Expected Results:
- object: Slow baseline (~10-20s for 100 gates)
- torch: 0.5-1.4x (conversion overhead dominates)
- jax: 3-10x speedup (lazy conversion + JIT compilation)

Usage:
    uv run python experiments/test_backend_comparison.py

    # Test specific backend only:
    uv run python experiments/test_backend_comparison.py --backend jax

    # Skip slow backends:
    uv run python experiments/test_backend_comparison.py --skip-object

Author: BlueQubit Transpiler Project
Date: 2026-02-20
"""

import time
import sys
from pathlib import Path
import argparse
from typing import Dict, List, Tuple, Optional

from qiskit import QuantumCircuit
import numpy as np

# Add experiments directory to path for proper package imports
sys.path.insert(0, str(Path(__file__).parent))

from lib.mps_verification import (
    qiskit_to_mps,
    mps_fidelity,
    QUIMB_AVAILABLE
)


def create_test_circuit(num_qubits: int, num_gates: int, seed: int = 42) -> QuantumCircuit:
    """Create a random test circuit with specified size.

    Uses U3+CZ gate set to match peaked circuit structure.

    Args:
        num_qubits: Number of qubits
        num_gates: Target number of gates (approximate)
        seed: Random seed for reproducibility

    Returns:
        QuantumCircuit with ~num_gates gates
    """
    np.random.seed(seed)
    qc = QuantumCircuit(num_qubits)

    # Estimate gates needed (70% 1Q, 30% 2Q to match peaked circuits)
    num_1q = int(num_gates * 0.7)
    num_2q = int(num_gates * 0.3)

    # Add U3 gates (1-qubit)
    for _ in range(num_1q):
        q = np.random.randint(num_qubits)
        theta, phi, lam = np.random.uniform(0, 2*np.pi, 3)
        qc.u(theta, phi, lam, q)

    # Add CZ gates (2-qubit)
    for _ in range(num_2q):
        if num_qubits < 2:
            break
        q1, q2 = np.random.choice(num_qubits, 2, replace=False)
        qc.cz(q1, q2)

    return qc


def load_p6_subset(num_gates: int) -> QuantumCircuit:
    """Load first N gates from P6 circuit.

    Args:
        num_gates: Number of gates to extract

    Returns:
        Subset of P6 circuit

    Raises:
        FileNotFoundError: If P6 circuit file not found
    """
    p6_path = Path(__file__).parent.parent / "P6_low_hill.qasm"

    if not p6_path.exists():
        raise FileNotFoundError(
            f"P6 circuit not found at {p6_path}. "
            "Using synthetic circuit instead."
        )

    qc_full = QuantumCircuit.from_qasm_file(str(p6_path))

    # Extract first num_gates gates
    qc_subset = QuantumCircuit(qc_full.num_qubits)
    gate_count = 0

    for instr in qc_full.data:
        if gate_count >= num_gates:
            break
        qc_subset.append(instr)
        gate_count += 1

    return qc_subset


def benchmark_backend(
    qc: QuantumCircuit,
    backend: str,
    max_bond: int = 256,
    num_runs: int = 1
) -> Dict[str, float]:
    """Benchmark a single backend on given circuit.

    Args:
        qc: Test circuit
        backend: Backend name ('jax', 'torch', 'object')
        max_bond: Bond dimension
        num_runs: Number of runs for averaging

    Returns:
        Dict with 'time', 'fidelity', 'time_std' keys
    """
    times = []

    for run in range(num_runs):
        start = time.time()

        # Convert to MPS twice (to compute overlap)
        mps1 = qiskit_to_mps(qc, max_bond=max_bond, backend=backend)
        mps2 = qiskit_to_mps(qc, max_bond=max_bond, backend=backend)

        # Compute fidelity (should be 1.0 for identical circuits)
        fidelity = mps_fidelity(mps1, mps2)

        elapsed = time.time() - start
        times.append(elapsed)

    return {
        'time': np.mean(times),
        'time_std': np.std(times) if num_runs > 1 else 0.0,
        'fidelity': fidelity
    }


def run_benchmark_suite(
    backends: List[str] = ['object', 'torch', 'jax'],
    test_p6_real: bool = True,
    verbose: bool = True
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run comprehensive benchmark suite.

    Args:
        backends: List of backends to test
        test_p6_real: If True, test on real P6 subsets; else use synthetic
        verbose: Print progress messages

    Returns:
        Nested dict: {circuit_name: {backend: {metric: value}}}
    """
    results = {}

    # Define test circuits
    test_configs = [
        ('small_5q_20g', create_test_circuit(5, 20), 256),
        ('medium_10q_50g', create_test_circuit(10, 50), 256),
    ]

    # Add P6 subsets if requested
    if test_p6_real:
        try:
            test_configs.extend([
                ('p6_60q_100g', load_p6_subset(100), 256),
                ('p6_60q_200g', load_p6_subset(200), 512),
            ])
        except FileNotFoundError as e:
            if verbose:
                print(f"⚠ {e}")
                print("  Using synthetic 60q circuits instead")
            test_configs.extend([
                ('synthetic_60q_100g', create_test_circuit(60, 100), 256),
                ('synthetic_60q_200g', create_test_circuit(60, 200), 512),
            ])

    # Run benchmarks
    for circuit_name, qc, max_bond in test_configs:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Circuit: {circuit_name} ({qc.num_qubits}q, {qc.size()} gates)")
            print(f"{'='*60}")

        results[circuit_name] = {}

        for backend in backends:
            if verbose:
                print(f"\n  Testing backend: {backend}")

            try:
                result = benchmark_backend(
                    qc, backend, max_bond=max_bond, num_runs=1
                )
                results[circuit_name][backend] = result

                if verbose:
                    print(f"    Time: {result['time']:.2f}s")
                    print(f"    Fidelity: {result['fidelity']:.10f}")

                    # Check correctness
                    if abs(result['fidelity'] - 1.0) > 1e-6:
                        print(f"    ⚠ WARNING: Fidelity not 1.0! Backend may be incorrect.")

            except Exception as e:
                if verbose:
                    print(f"    ✗ ERROR: {e}")
                results[circuit_name][backend] = {
                    'time': None,
                    'fidelity': None,
                    'error': str(e)
                }

    return results


def print_summary_table(results: Dict[str, Dict[str, Dict[str, float]]]):
    """Print formatted summary table with speedups.

    Args:
        results: Benchmark results from run_benchmark_suite()
    """
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)

    # Get all backends that were tested
    all_backends = set()
    for circuit_results in results.values():
        all_backends.update(circuit_results.keys())
    all_backends = sorted(all_backends)

    # Print header
    header = f"{'Circuit':<20}"
    for backend in all_backends:
        header += f" | {backend:>12}"
    header += " | Best"
    print(header)
    print("-" * len(header))

    # Print results for each circuit
    for circuit_name, circuit_results in results.items():
        # Get baseline time (object backend)
        baseline_time = circuit_results.get('object', {}).get('time')

        # Build row
        row = f"{circuit_name:<20}"

        for backend in all_backends:
            result = circuit_results.get(backend, {})
            time_val = result.get('time')
            fidelity = result.get('fidelity')

            if time_val is None:
                row += f" | {'ERROR':>12}"
            else:
                # Calculate speedup relative to object backend
                if baseline_time and baseline_time > 0:
                    speedup = baseline_time / time_val
                    row += f" | {time_val:>6.2f}s ({speedup:.1f}x)"
                else:
                    row += f" | {time_val:>6.2f}s"

                # Check fidelity
                if fidelity is not None and abs(fidelity - 1.0) > 1e-6:
                    row += " ⚠"

        # Identify best backend
        valid_backends = {
            b: circuit_results[b]['time']
            for b in all_backends
            if circuit_results.get(b, {}).get('time') is not None
        }

        if valid_backends:
            best_backend = min(valid_backends, key=valid_backends.get)
            row += f" | {best_backend}"
        else:
            row += " | None"

        print(row)

    print("="*80)
    print("\nLegend:")
    print("  Time shown as: <seconds>s (<speedup>x relative to object backend)")
    print("  ⚠ = Fidelity not 1.0 (correctness issue)")
    print("  ERROR = Backend failed")


def main():
    """Run benchmark suite and print results."""
    parser = argparse.ArgumentParser(
        description="Benchmark opt_einsum backends for MPS verification"
    )
    parser.add_argument(
        '--backend',
        choices=['object', 'torch', 'jax', 'all'],
        default='all',
        help='Backend to test (default: all)'
    )
    parser.add_argument(
        '--skip-object',
        action='store_true',
        help='Skip slow object backend'
    )
    parser.add_argument(
        '--skip-p6',
        action='store_true',
        help='Skip P6 real circuits (use synthetic only)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=True,
        help='Print detailed progress'
    )

    args = parser.parse_args()

    # Check quimb availability
    if not QUIMB_AVAILABLE:
        print("✗ ERROR: quimb is not installed")
        print("  Install with: pip install quimb")
        sys.exit(1)

    print("Backend Performance Investigation")
    print("=" * 60)
    print("\nGoal: Find backend with >5x speedup while maintaining F≈1.0")
    print("\nExpected Results:")
    print("  - object: Slow baseline (pure Python)")
    print("  - torch:  0.5-1.4x (conversion overhead)")
    print("  - jax:    3-10x speedup (lazy conversion + JIT)")

    # Determine backends to test
    if args.backend == 'all':
        backends = ['jax', 'torch']  # JAX first (most promising)
        if not args.skip_object:
            backends.insert(0, 'object')  # Add object as baseline
    else:
        backends = [args.backend]

    print(f"\nTesting backends: {', '.join(backends)}")

    # Run benchmarks
    results = run_benchmark_suite(
        backends=backends,
        test_p6_real=not args.skip_p6,
        verbose=args.verbose
    )

    # Print summary
    print_summary_table(results)

    # Recommendation
    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)

    # Find best backend for medium circuit
    medium_results = results.get('medium_10q_50g', {})
    if medium_results:
        valid_backends = {
            b: medium_results[b]['time']
            for b in backends
            if medium_results.get(b, {}).get('time') is not None
        }

        if valid_backends:
            best_backend = min(valid_backends, key=valid_backends.get)
            baseline_time = medium_results.get('object', {}).get('time')
            best_time = valid_backends[best_backend]

            if baseline_time:
                speedup = baseline_time / best_time
                print(f"\nBest backend: {best_backend}")
                print(f"  Speedup: {speedup:.1f}x on medium circuit (10q, 50g)")

                if speedup >= 5:
                    print(f"  ✅ MEETS GOAL (>5x speedup)")
                elif speedup >= 3:
                    print(f"  ⚠ GOOD but below 5x target")
                else:
                    print(f"  ✗ Below 3x threshold - not worth complexity")
            else:
                print(f"\nBest backend: {best_backend}")
                print("  (No baseline for comparison)")


if __name__ == '__main__':
    main()
