"""
13_verify_zxpass.py — Verify fidelity of qiskit-zx-transpiler results.

Focus on P9 and P10 where ZXPass claims ~95% reduction.

Uses classical shadows for global fidelity verification (replaces unreliable subcircuit fidelity).
"""

import os
import sys
import time
import warnings
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import PassManager
from qiskit.quantum_info import Statevector

# Suppress warnings
warnings.filterwarnings("ignore")

# Classical shadows verification
from lib.classical_shadows import (
    derandomized_pauli_shadow,
    estimate_fidelity_from_shadow,
    QUIMB_AVAILABLE as SHADOWS_AVAILABLE
)

# Add external repo to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "external", "qiskit-zx-transpiler"))
try:
    from zxpass import ZXPass
except ImportError:
    print("Error: Could not import zxpass.")
    sys.exit(1)

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}


def verify_with_classical_shadows(qc_orig, qc_opt, circuit_name):
    """Verify using classical shadows (global fidelity estimation)."""
    print(f"\n{'='*60}")
    print(f"Classical Shadows Verification: {circuit_name}")
    print(f"{'='*60}")

    if not SHADOWS_AVAILABLE:
        print("SKIPPED: quimb not installed")
        print("Install with: pip install quimb")
        return None

    try:
        start_time = time.time()

        # Sample 2000 snapshots (enough for ±0.01 error bars)
        print(f"Sampling 2000 shadow snapshots from optimized circuit...")
        bits, recipes = derandomized_pauli_shadow(
            qc_opt,
            n_snapshots=2000,
            max_bond=1024,
            seed=42
        )

        # Estimate fidelity
        print("\nEstimating global fidelity...")
        fid, error = estimate_fidelity_from_shadow(
            qc_orig, qc_opt,
            bits, recipes,
            use_sxes=True,
            max_bond=1024
        )

        elapsed = time.time() - start_time

        print(f"\n{'─'*60}")
        print("Results:")
        print(f"{'─'*60}")
        print(f"  Fidelity: {fid:.6f} ± {error:.6f}")
        print(f"  Snapshots: {len(bits)}")
        print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

        # Verdict
        if fid > 0.99:
            print(f"  ✓ PASS: High fidelity (F > 0.99)")
            verdict = "PASS"
        elif fid > 0.95:
            print(f"  ⚠ WARNING: Moderate fidelity (0.95 < F < 0.99)")
            verdict = "WARNING"
        else:
            print(f"  ✗ FAIL: Low fidelity (F < 0.95)")
            verdict = "FAIL"

        return {'fidelity': fid, 'error': error, 'time': elapsed, 'verdict': verdict}

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


def verify_zxpass():
    """Run ZXPass on P9 and P10, verify with classical shadows."""

    results = {}

    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"\nSkipping {name}: file not found at {filepath}")
            continue

        print(f"\n{'='*60}")
        print(f"ZXPass Optimization: {name}")
        print(f"{'='*60}")

        # Load original circuit
        qc_orig = QuantumCircuit.from_qasm_file(filepath)
        orig_gates = sum(qc_orig.count_ops().values())
        print(f"Original circuit: {qc_orig.num_qubits}q, {orig_gates} gates")

        # Optimize with ZXPass
        print("\nRunning ZXPass (full_reduce)...")
        try:
            pass_manager = PassManager(ZXPass())
            qc_opt = pass_manager.run(qc_orig)

            opt_gates = sum(qc_opt.count_ops().values())
            reduction = (1 - opt_gates/orig_gates) * 100

            print(f"Optimized circuit: {qc_opt.num_qubits}q, {opt_gates} gates")
            print(f"Reduction: {reduction:.1f}%")

        except Exception as e:
            print(f"ERROR during ZXPass optimization: {e}")
            continue

        # Verify with classical shadows
        result = verify_with_classical_shadows(qc_orig, qc_opt, name)
        if result:
            results[name] = result

    # Summary
    print(f"\n{'='*60}")
    print("VERIFICATION SUMMARY")
    print(f"{'='*60}")
    for name, result in results.items():
        print(f"{name}:")
        print(f"  Fidelity: {result['fidelity']:.6f} ± {result['error']:.6f}")
        print(f"  Verdict: {result['verdict']}")
        print(f"  Time: {result['time']/60:.1f} min")

    return results

if __name__ == "__main__":
    print("ZXPass Fidelity Verification with Classical Shadows")
    print("="*60)
    print("This script verifies qiskit-zx-transpiler optimizations on P9/P10")
    print("using classical shadows for global fidelity estimation.")
    print("="*60)

    verify_zxpass()
