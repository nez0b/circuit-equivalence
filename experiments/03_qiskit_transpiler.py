"""
03_qiskit_transpiler.py - Qiskit transpiler & approximate transpilation

Tests:
1. Qiskit transpile optimization_level=3 with basis_gates=['u3','cz']
2. Qiskit approximate transpilation (approximation_degree=0.999)
3. approximation_degree sweep (1.0, 0.999, 0.99, 0.95, 0.9)
"""

from qiskit import QuantumCircuit
from qiskit.compiler import transpile
import time
import os

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}


def analyze_transpiled(qc_tr, label=""):
    """Print analysis of a transpiled circuit."""
    ops = qc_tr.count_ops()
    total = sum(ops.values())
    depth = qc_tr.depth()

    one_q = sum(c for g, c in ops.items() if g in ("u", "u3", "u2", "u1", "rz", "rx", "ry", "h", "s", "t", "sdg", "tdg", "id", "x", "y", "z"))
    two_q = sum(c for g, c in ops.items() if g in ("cz", "cx", "cnot", "rzz", "cphase", "swap"))

    print(f"  {label}")
    print(f"    Total gates: {total}, Depth: {depth}")
    print(f"    1Q: {one_q}, 2Q: {two_q}")
    print(f"    Gate types: {dict(ops)}")
    return {"total": total, "depth": depth, "1q": one_q, "2q": two_q, "ops": dict(ops)}


def run_experiments(name, filepath):
    """Run all Qiskit transpiler experiments on a circuit."""
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")

    qc = QuantumCircuit.from_qasm_file(filepath)
    ops_orig = qc.count_ops()
    print(f"Original: {sum(ops_orig.values())} gates, depth {qc.depth()}")
    print(f"  Gate types: {dict(ops_orig)}")

    results = {}

    # --- Experiment 1: Standard optimization level 3, keep original basis ---
    print(f"\n--- Experiment 1: transpile(optimization_level=3, basis_gates=original) ---")
    basis = list(set(qc.count_ops()))
    start = time.time()
    qc_tr1 = transpile(qc, basis_gates=basis, optimization_level=3)
    t1 = time.time() - start
    print(f"  Time: {t1:.2f}s")
    results["opt3_orig_basis"] = analyze_transpiled(qc_tr1, "opt_level=3, original basis")

    # --- Experiment 2: Optimization level 3, target U3+CZ ---
    print(f"\n--- Experiment 2: transpile(optimization_level=3, basis_gates=['u3','cz']) ---")
    start = time.time()
    qc_tr2 = transpile(qc, basis_gates=["u3", "cz"], optimization_level=3)
    t2 = time.time() - start
    print(f"  Time: {t2:.2f}s")
    results["opt3_u3cz"] = analyze_transpiled(qc_tr2, "opt_level=3, u3+cz basis")

    # --- Experiment 3: Approximate transpilation sweep ---
    print(f"\n--- Experiment 3: Approximate transpilation sweep ---")
    approx_degrees = [1.0, 0.999, 0.99, 0.95, 0.9]

    for approx in approx_degrees:
        start = time.time()
        try:
            qc_tr = transpile(
                qc,
                basis_gates=basis,
                approximation_degree=approx,
                optimization_level=3,
            )
            t = time.time() - start
            print(f"\n  approximation_degree={approx}:")
            print(f"  Time: {t:.2f}s")
            r = analyze_transpiled(qc_tr, f"approx_degree={approx}")
            results[f"approx_{approx}"] = r
        except Exception as e:
            print(f"\n  approximation_degree={approx}: ERROR - {e}")

    # --- Experiment 4: Approximate with U3+CZ target ---
    print(f"\n--- Experiment 4: Approximate + U3+CZ basis ---")
    for approx in [0.999, 0.99, 0.95]:
        start = time.time()
        try:
            qc_tr = transpile(
                qc,
                basis_gates=["u3", "cz"],
                approximation_degree=approx,
                optimization_level=3,
            )
            t = time.time() - start
            print(f"\n  approx={approx}, basis=u3+cz:")
            print(f"  Time: {t:.2f}s")
            r = analyze_transpiled(qc_tr, f"approx={approx}, u3+cz")
            results[f"approx_u3cz_{approx}"] = r
        except Exception as e:
            print(f"\n  approx={approx}, basis=u3+cz: ERROR - {e}")

    return results


def main():
    print("=" * 70)
    print("  QISKIT TRANSPILER EXPERIMENTS")
    print("=" * 70)

    all_results = {}
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue
        all_results[name] = run_experiments(name, filepath)

    # Final summary
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY: Gate Count Comparison")
    print(f"{'='*70}")
    print(f"{'Circuit':<22} {'Method':<30} {'Total':>7} {'2Q':>7} {'Depth':>7}")
    print("-" * 76)
    for name, results in all_results.items():
        for method, data in results.items():
            print(f"{name:<22} {method:<30} {data['total']:>7} {data['2q']:>7} {data['depth']:>7}")
        print()


if __name__ == "__main__":
    main()
