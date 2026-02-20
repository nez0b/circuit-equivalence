"""Progressive Backend Scaling Test

Find the circuit size where JAX/PyTorch backends become faster than object backend.

Strategy:
- Test progressively larger circuits: 10, 20, 30, 50, 75, 100 gates
- Stop early if memory issues or time exceeds 60s
- Use smaller bond dimensions for faster testing

Usage:
    uv run python experiments/test_backend_scaling.py

Author: BlueQubit Transpiler Project
Date: 2026-02-20
"""

import time
import sys
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit

sys.path.insert(0, str(Path(__file__).parent))

from lib.mps_verification import (
    qiskit_to_mps,
    mps_fidelity,
    QUIMB_AVAILABLE
)


def create_test_circuit(num_qubits: int, num_gates: int) -> QuantumCircuit:
    """Create random U3+CZ circuit."""
    np.random.seed(42)
    qc = QuantumCircuit(num_qubits)

    num_1q = int(num_gates * 0.7)
    num_2q = int(num_gates * 0.3)

    for _ in range(num_1q):
        q = np.random.randint(num_qubits)
        theta, phi, lam = np.random.uniform(0, 2*np.pi, 3)
        qc.u(theta, phi, lam, q)

    for _ in range(num_2q):
        if num_qubits < 2:
            break
        q1, q2 = np.random.choice(num_qubits, 2, replace=False)
        qc.cz(q1, q2)

    return qc


def time_mps_construction(qc: QuantumCircuit, backend: str, max_bond: int = 128) -> float:
    """Time a single MPS construction + overlap computation."""
    start = time.time()
    mps1 = qiskit_to_mps(qc, max_bond=max_bond, backend=backend)
    mps2 = qiskit_to_mps(qc, max_bond=max_bond, backend=backend)
    fidelity = mps_fidelity(mps1, mps2)
    elapsed = time.time() - start

    # Verify correctness
    if abs(fidelity - 1.0) > 1e-6:
        print(f"    ⚠ WARNING: {backend} fidelity = {fidelity:.10f} (expected 1.0)")

    return elapsed


def main():
    if not QUIMB_AVAILABLE:
        print("✗ quimb not installed")
        sys.exit(1)

    print("Backend Scaling Investigation")
    print("=" * 70)
    print("Finding crossover point where JAX/PyTorch beats object backend\n")

    # Test configuration
    gate_counts = [10, 20, 30, 50, 75, 100]
    backends = ['object', 'jax', 'torch']
    num_qubits = 10
    max_bond = 128  # Lower for faster testing

    print(f"Circuit: {num_qubits} qubits, bond dimension χ={max_bond}")
    print(f"Testing gate counts: {gate_counts}")
    print(f"Backends: {', '.join(backends)}\n")

    # Store results
    results = {backend: [] for backend in backends}

    # Progressive scaling test
    for num_gates in gate_counts:
        print(f"\n{num_gates} gates:")
        print("-" * 50)

        # Create test circuit
        qc = create_test_circuit(num_qubits, num_gates)
        actual_gates = qc.size()

        times = {}
        for backend in backends:
            try:
                elapsed = time_mps_construction(qc, backend, max_bond)
                times[backend] = elapsed
                results[backend].append((num_gates, elapsed))
                print(f"  {backend:8s}: {elapsed:6.3f}s", end="")

                # Calculate speedup relative to object
                if backend != 'object' and 'object' in times:
                    speedup = times['object'] / elapsed
                    print(f"  ({speedup:4.1f}x)", end="")
                    if speedup > 1:
                        print(" ✓", end="")

                print()

                # Safety: stop if taking too long
                if elapsed > 60:
                    print(f"\n  ⚠ {backend} taking too long, stopping test")
                    break

            except Exception as e:
                print(f"  {backend:8s}: ERROR - {e}")
                break

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Find crossover point for each backend
    for backend in ['jax', 'torch']:
        if backend not in results or 'object' not in results:
            continue

        print(f"\n{backend.upper()} vs object:")

        crossover = None
        for gates, time_backend in results[backend]:
            # Find corresponding object time
            object_time = next((t for g, t in results['object'] if g == gates), None)
            if object_time is None:
                continue

            speedup = object_time / time_backend
            print(f"  {gates:3d} gates: {speedup:4.1f}x", end="")

            if speedup > 1.0 and crossover is None:
                crossover = gates
                print(" ← crossover", end="")

            if speedup >= 5.0:
                print(" ← 5x goal!", end="")

            print()

        if crossover:
            print(f"  → Crossover at ~{crossover} gates")
        else:
            print(f"  → No crossover found (object still faster)")

    # Recommendation
    print("\n" + "=" * 70)
    print("RECOMMENDATION")
    print("=" * 70)

    # Check if any backend achieves 5x at 100 gates
    if results['jax'] and results['object']:
        jax_100 = next((t for g, t in results['jax'] if g == 100), None)
        obj_100 = next((t for g, t in results['object'] if g == 100), None)

        if jax_100 and obj_100:
            speedup = obj_100 / jax_100
            print(f"\nJAX at 100 gates: {speedup:.1f}x speedup")

            if speedup >= 5:
                print("  ✅ MEETS 5x GOAL - Adopt JAX backend")
            elif speedup >= 3:
                print("  ⚠ Good (3-5x) but below goal")
                print("  Consider testing on larger circuits (200+ gates)")
            else:
                print("  ✗ Below 3x - not worth complexity")
                print("  Keep object backend for simplicity")

    print()


if __name__ == '__main__':
    main()
