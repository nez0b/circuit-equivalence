"""
10_verify_hybrid_results.py — Verify the "too good to be true" results from Hybrid Optimization

Focus:
1. P10 (Eternal Mountain): PyZX Full Reduce -> 224 gates (96% reduction).
   - Use MQT QCEC (handles permutations).
   - Use Classical Shadows for cross-validation
2. P9 (Grand Summit): PyZX Full Reduce -> 2675 gates (31% reduction).
   - Use Classical Shadows for verification

Classical shadows added as secondary verification to cross-validate QCEC results.
"""

import os
import time
import numpy as np
import pyzx as zx
from qiskit import QuantumCircuit, transpile, qasm2
from qiskit.quantum_info import Statevector
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

try:
    from mqt import qcec
except ImportError:
    qcec = None
    print("MQT QCEC not found. Skipping equivalence checks.")

# Classical shadows verification
from lib.classical_shadows import (
    derandomized_pauli_shadow,
    estimate_fidelity_from_shadow,
    QUIMB_AVAILABLE as SHADOWS_AVAILABLE
)

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    # "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    # "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}

def qiskit_to_pyzx(qc):
    return zx.Circuit.from_qasm(qasm2.dumps(qc))

def pyzx_to_qiskit(zx_circ):
    return QuantumCircuit.from_qasm_str(zx_circ.to_qasm())

def check_qcec(qc_orig, qc_opt, label=""):
    """Verify equivalence using MQT QCEC (handles permutations)."""
    if qcec is None:
        return "Skipped (No QCEC)"

    # QCEC handles 60 qubits using DDs. If one circuit is small, it might be fast.
    print(f"  Running QCEC verification ({label})...")
    start = time.time()
    try:
        # qcec.verify returns an EquivalenceCriterion
        result = qcec.verify(qc_orig, qc_opt)
        t = time.time() - start
        print(f"  QCEC Result: {result.equivalence} ({t:.2f}s)")
        return str(result.equivalence)
    except Exception as e:
        print(f"  QCEC Failed: {e}")
        return f"Error: {e}"


def verify_hybrid_with_shadows(qc_orig, qc_opt, method_name):
    """Verify hybrid optimization with classical shadows."""
    print(f"\n{'─'*60}")
    print(f"Classical Shadows Verification: {method_name}")
    print(f"{'─'*60}")

    if not SHADOWS_AVAILABLE:
        print("SKIPPED: quimb not installed")
        print("Install with: pip install quimb")
        return None

    try:
        start_time = time.time()

        # Sample 1500 snapshots (faster, ±0.012 error bars)
        print(f"Sampling 1500 shadow snapshots...")
        bits, recipes = derandomized_pauli_shadow(
            qc_opt, n_snapshots=1500, max_bond=1024, seed=42
        )

        # Estimate fidelity
        print("\nEstimating fidelity...")
        fid, error = estimate_fidelity_from_shadow(
            qc_orig, qc_opt, bits, recipes, use_sxes=True, max_bond=1024
        )

        elapsed = time.time() - start_time

        print(f"\nFidelity: {fid:.6f} ± {error:.6f}")
        print(f"Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

        return {'fidelity': fid, 'error': error, 'time': elapsed}

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None

def run_verification():
    """Run PyZX full_reduce on circuits and verify with QCEC + classical shadows."""

    results = {}

    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"\nSkipping {name}: file not found")
            continue

        print(f"\n{'='*60}")
        print(f"Verifying Hybrid Result: {name}")
        print(f"{'='*60}")

        qc_orig = QuantumCircuit.from_qasm_file(filepath)
        orig_gates = sum(qc_orig.count_ops().values())
        print(f"Original circuit: {qc_orig.num_qubits}q, {orig_gates} gates")

        # 1. Generate PyZX Full Reduce result
        print(f"\nGenerating PyZX Full Reduce circuit...")
        try:
            g = zx.Circuit.from_qasm_file(filepath).to_graph()
            zx.full_reduce(g)
            zx_circ = zx.extract_circuit(g)
            qc_opt = pyzx_to_qiskit(zx_circ)

            # Transpile to match basis
            qc_opt = transpile(qc_opt, basis_gates=['u3', 'cz'], optimization_level=3)

            opt_gates = sum(qc_opt.count_ops().values())
            reduction = (1 - opt_gates/orig_gates) * 100

            print(f"Optimized circuit: {qc_opt.num_qubits}q, {opt_gates} gates")
            print(f"Reduction: {reduction:.1f}%")

        except Exception as e:
            print(f"ERROR during PyZX optimization: {e}")
            continue

        # 2. Run QCEC verification
        qcec_result = check_qcec(qc_orig, qc_opt, label="PyZX Full Reduce")

        # 3. Run classical shadows verification (cross-check)
        shadows_result = verify_hybrid_with_shadows(qc_orig, qc_opt, "PyZX Full Reduce")

        # 4. Cross-validation
        print(f"\n{'─'*60}")
        print("Cross-Validation:")
        print(f"{'─'*60}")

        if qcec_result and shadows_result:
            qcec_equiv = (qcec_result == 'equivalent')
            shadows_equiv = (shadows_result['fidelity'] > 0.99)

            print(f"  QCEC: {qcec_result}")
            print(f"  Shadows: F = {shadows_result['fidelity']:.6f} ± {shadows_result['error']:.6f}")

            if qcec_equiv and shadows_equiv:
                print("\n  ✓ Both methods agree: circuits are equivalent")
                verdict = "PASS"
            elif qcec_equiv and not shadows_equiv:
                print("\n  ⚠ WARNING: QCEC says equivalent but shadows show low fidelity!")
                print("     Possible permutation or global phase issue")
                verdict = "WARNING"
            elif not qcec_equiv and shadows_equiv:
                print("\n  ⚠ WARNING: Shadows show high fidelity but QCEC says not equivalent!")
                print("     Possible QCEC timeout or error")
                verdict = "WARNING"
            else:
                print("\n  ✗ Both methods agree: circuits are NOT equivalent")
                verdict = "FAIL"

            results[name] = {
                'qcec': qcec_result,
                'shadows': shadows_result,
                'verdict': verdict
            }

        elif qcec_result:
            print(f"  QCEC only: {qcec_result}")
            results[name] = {'qcec': qcec_result, 'shadows': None, 'verdict': 'PARTIAL'}

        elif shadows_result:
            print(f"  Shadows only: F = {shadows_result['fidelity']:.6f}")
            results[name] = {'qcec': None, 'shadows': shadows_result, 'verdict': 'PARTIAL'}

    # Summary
    print(f"\n{'='*60}")
    print("VERIFICATION SUMMARY")
    print(f"{'='*60}")
    for name, result in results.items():
        print(f"\n{name}:")
        if result.get('qcec'):
            print(f"  QCEC: {result['qcec']}")
        if result.get('shadows'):
            print(f"  Shadows: {result['shadows']['fidelity']:.6f} ± {result['shadows']['error']:.6f}")
        print(f"  Verdict: {result['verdict']}")

    return results

if __name__ == "__main__":
    print("Hybrid Optimization Verification (QCEC + Classical Shadows)")
    print("="*60)
    print("This script verifies PyZX full_reduce optimizations on P9")
    print("using both QCEC and classical shadows for cross-validation.")
    print("="*60)

    run_verification()
