#!/usr/bin/env python
"""Benchmark PyTorch backend vs object backend for MPS verification.

Compares:
- backend='object': Pure Python (baseline implementation)
- backend='torch': PyTorch CPU/GPU (new implementation)

Tests on:
- Small circuit (5q, 20 gates): Quick baseline
- Medium circuit (P6, 60q, ~100 gates): Practical test
- Large circuit (P9 first 200 gates): Scalability check

Usage:
    uv run python experiments/test_pytorch_backend.py

Expected Results:
- Small: Both backends fast (<5s)
- Medium: PyTorch 5-10x faster than object
- Large: PyTorch enables practical verification

Author: Generated for BlueQubit Transpiler Project
Date: 2026-02-20
"""

import time
import sys
from pathlib import Path
from qiskit import QuantumCircuit, transpile


def create_random_circuit(n_qubits: int, n_gates: int) -> QuantumCircuit:
    """Create a random quantum circuit for testing.

    Args:
        n_qubits: Number of qubits
        n_gates: Approximate number of gates

    Returns:
        Random QuantumCircuit with U3 + CZ gates
    """
    import numpy as np

    qc = QuantumCircuit(n_qubits)

    # Add layers of random U3 + CZ gates
    np.random.seed(42)  # Reproducible
    for _ in range(n_gates // 2):
        # Random U3 on each qubit
        for q in range(n_qubits):
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, 2 * np.pi)
            lam = np.random.uniform(0, 2 * np.pi)
            qc.u(theta, phi, lam, q)

        # Random CZ gates
        if n_qubits > 1:
            q1 = np.random.randint(0, n_qubits)
            q2 = np.random.randint(0, n_qubits)
            if q1 != q2:
                qc.cz(q1, q2)

    return qc


def truncate_circuit(qc: QuantumCircuit, max_gates: int) -> QuantumCircuit:
    """Truncate circuit to first N gates.

    Args:
        qc: Original circuit
        max_gates: Maximum number of gates to keep

    Returns:
        Truncated circuit
    """
    qc_truncated = QuantumCircuit(qc.num_qubits)

    gate_count = 0
    for instruction in qc.data:
        if gate_count >= max_gates:
            break
        qc_truncated.append(instruction)
        gate_count += 1

    return qc_truncated


def benchmark_backend(backend: str, qc: QuantumCircuit, max_bond: int) -> tuple:
    """Benchmark a single backend on a circuit.

    Args:
        backend: 'object' or 'torch'
        qc: Circuit to test
        max_bond: Maximum bond dimension

    Returns:
        (elapsed_time, fidelity, success)
    """
    from experiments.lib.autoray_config import configure_autoray
    from experiments.lib.mps_verification import mps_overlap_fidelity

    # Reconfigure with specified backend
    try:
        configure_autoray(force=True, verbose=False, backend=backend)
    except Exception as e:
        return (None, None, False, str(e))

    # Run MPS overlap calculation (qc vs itself should give F≈1.0)
    try:
        start = time.time()
        fidelity = mps_overlap_fidelity(qc, qc, max_bond=max_bond)
        elapsed = time.time() - start
        return (elapsed, fidelity, True, None)
    except Exception as e:
        return (None, None, False, str(e))


def main():
    """Run benchmark suite."""
    print("=" * 70)
    print("PyTorch Backend Benchmark")
    print("=" * 70)
    print()

    # Check if PyTorch is available
    try:
        import torch
        device = 'CUDA' if torch.cuda.is_available() else 'CPU'
        print(f"✓ PyTorch available: v{torch.__version__} ({device})")
    except ImportError:
        print("✗ PyTorch not available - will only test object backend")
        print("  Install with: uv add torch")
        torch_available = False
    else:
        torch_available = True

    print()

    # Define test cases: (name, n_qubits, n_gates, max_bond)
    test_cases = [
        ("Small", 5, 20, 64, "Quick baseline"),
        ("Medium-1", 10, 50, 128, "Moderate complexity"),
    ]

    # Add real circuit tests if files exist
    for circuit_file, name, max_gates, chi, desc in [
        ("P6_low_hill.qasm", "P6-100", 100, 256, "P6 first 100 gates"),
        ("P9_grand_summit.qasm", "P9-200", 200, 256, "P9 first 200 gates"),
    ]:
        if Path(circuit_file).exists():
            test_cases.append((name, circuit_file, max_gates, chi, desc))

    # Run benchmarks
    results = []
    for test_case in test_cases:
        if len(test_case) == 5:
            name, arg, max_gates, chi, desc = test_case
            if isinstance(arg, str):
                # Load and truncate real circuit
                qc = QuantumCircuit.from_qasm_file(arg)
                qc = truncate_circuit(qc, max_gates)
                nq = qc.num_qubits
                ng = qc.size()
            else:
                # Create random circuit
                nq, ng = arg, max_gates
                qc = create_random_circuit(nq, ng)
        else:
            name, nq, ng, chi, desc = test_case
            qc = create_random_circuit(nq, ng)

        print(f"{name}: {nq}q, {ng} gates, χ={chi}")
        print(f"  Description: {desc}")

        # Test object backend (baseline)
        print("  Testing object backend...", end=" ", flush=True)
        t_obj, f_obj, success_obj, err_obj = benchmark_backend('object', qc, chi)
        if success_obj:
            print(f"✓ {t_obj:6.2f}s  F={f_obj:.6f}")
        else:
            print(f"✗ FAILED - {err_obj}")

        # Test torch backend (if available)
        if torch_available:
            print("  Testing torch backend...", end=" ", flush=True)
            t_torch, f_torch, success_torch, err_torch = benchmark_backend('torch', qc, chi)
            if success_torch:
                if success_obj and t_obj:
                    speedup = t_obj / t_torch
                    print(f"✓ {t_torch:6.2f}s  F={f_torch:.6f}  ({speedup:.1f}x speedup)")
                else:
                    print(f"✓ {t_torch:6.2f}s  F={f_torch:.6f}")
            else:
                print(f"✗ FAILED - {err_torch}")
        else:
            t_torch, success_torch = None, False

        print()

        # Store results
        results.append({
            'name': name,
            'qubits': nq,
            'gates': ng,
            'chi': chi,
            'object_time': t_obj,
            'object_fidelity': f_obj,
            'object_success': success_obj,
            'torch_time': t_torch,
            'torch_success': success_torch,
        })

    # Summary
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print()

    if torch_available:
        successful_comparisons = [
            r for r in results
            if r['object_success'] and r['torch_success']
        ]

        if successful_comparisons:
            avg_speedup = sum(
                r['object_time'] / r['torch_time']
                for r in successful_comparisons
            ) / len(successful_comparisons)

            print(f"Average speedup (torch vs object): {avg_speedup:.1f}x")
            print()

            # Check if speedup meets target
            if avg_speedup >= 5.0:
                print("✅ SUCCESS: PyTorch backend achieves >5x speedup!")
                print("   Recommendation: Use 'torch' backend as default")
            elif avg_speedup >= 2.0:
                print("⚠ MODERATE: PyTorch backend achieves 2-5x speedup")
                print("   Recommendation: Consider using 'torch' for large circuits")
            else:
                print("❌ DISAPPOINTING: PyTorch backend <2x speedup")
                print("   Recommendation: Keep 'object' backend, document findings")
        else:
            print("⚠ No successful comparisons - cannot compute speedup")
    else:
        print("⚠ PyTorch not available - install to test performance improvements")
        print("   Install with: uv add torch")

    print()
    print("=" * 70)


if __name__ == '__main__':
    main()
