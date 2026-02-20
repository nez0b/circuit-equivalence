"""
16_bqskit_level2.py — BQSKit optimization level 2 test

Quick test of optimization_level=2 (medium) on all three circuits.
Level 2 should be fast (~30-60s per circuit) while being more aggressive than level 1.

If level 2 still shows gate inflation like level 1, we can conclude
BQSKit doesn't help at practical optimization levels.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.compiler import transpile
from qiskit.quantum_info import Statevector, state_fidelity
import time
import os
import warnings
warnings.filterwarnings("ignore")

# Import BQSKit
try:
    from bqskit import compile, Circuit
    BQSKIT_AVAILABLE = True
except ImportError:
    print("ERROR: bqskit not installed")
    BQSKIT_AVAILABLE = False

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}


def analyze_circuit(qc):
    """Analyze circuit gate counts."""
    ops = qc.count_ops()
    total = sum(ops.values())
    depth = qc.depth()
    two_q = sum(c for g, c in ops.items() if g in ("cz", "cx", "cnot", "rzz", "cphase", "swap"))
    return {"total": total, "depth": depth, "2q": two_q}


def extract_subcircuit(qc, qubit_indices):
    """Extract gates acting only on the given qubit indices."""
    sub_qc = QuantumCircuit(len(qubit_indices))
    idx_set = set(qubit_indices)
    idx_map = {q: i for i, q in enumerate(qubit_indices)}

    for instruction in qc.data:
        gate = instruction.operation
        qubits = [qc.find_bit(q).index for q in instruction.qubits]
        if all(q in idx_set for q in qubits):
            mapped_qubits = [idx_map[q] for q in qubits]
            sub_qc.append(gate, mapped_qubits)

    return sub_qc


def statevector_fidelity(qc_orig, qc_opt):
    """Compute exact statevector fidelity."""
    try:
        sv1 = Statevector.from_instruction(qc_orig)
        sv2 = Statevector.from_instruction(qc_opt)
        return state_fidelity(sv1, sv2)
    except:
        return None


def bqskit_optimize(qc, optimization_level=2):
    """Optimize circuit using BQSKit."""
    from qiskit import qasm2
    temp_file = "/tmp/bqskit_input.qasm"
    qasm2.dump(qc, temp_file)

    start = time.time()
    bqs_circuit = Circuit.from_file(temp_file)
    compiled = compile(bqs_circuit, optimization_level=optimization_level)
    t_compile = time.time() - start

    temp_out = "/tmp/bqskit_output.qasm"
    compiled.save(temp_out)
    qc_opt = QuantumCircuit.from_qasm_file(temp_out)

    os.remove(temp_file)
    os.remove(temp_out)

    return qc_opt, t_compile


def test_circuit(name, filepath):
    """Test BQSKit level 2 on a circuit."""
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")

    qc = QuantumCircuit.from_qasm_file(filepath)
    stats_orig = analyze_circuit(qc)
    print(f"\nOriginal: {stats_orig['total']} gates, {stats_orig['2q']} 2Q, depth {stats_orig['depth']}")

    # Qiskit baselines
    basis = list(set(qc.count_ops()))
    qc_qk3 = transpile(qc, basis_gates=basis, optimization_level=3)
    stats_qk3 = analyze_circuit(qc_qk3)
    reduction_qk3 = (stats_orig['total'] - stats_qk3['total']) / stats_orig['total'] * 100
    print(f"Qiskit opt=3: {stats_qk3['total']} gates ({reduction_qk3:+.1f}%)")

    qc_qka = transpile(qc, basis_gates=basis, optimization_level=3, approximation_degree=0.999)
    stats_qka = analyze_circuit(qc_qka)
    reduction_qka = (stats_orig['total'] - stats_qka['total']) / stats_orig['total'] * 100
    print(f"Qiskit approx=0.999: {stats_qka['total']} gates ({reduction_qka:+.1f}%)")

    # BQSKit level 2
    print(f"\n--- BQSKit optimization_level=2 ---")
    try:
        qc_bqs, t_compile = bqskit_optimize(qc, optimization_level=2)
        stats_bqs = analyze_circuit(qc_bqs)
        reduction_bqs = (stats_orig['total'] - stats_bqs['total']) / stats_orig['total'] * 100

        print(f"Time: {t_compile:.1f}s")
        print(f"Gates: {stats_bqs['total']} ({reduction_bqs:+.1f}%)")
        print(f"2Q gates: {stats_bqs['2q']}")
        print(f"Depth: {stats_bqs['depth']}")

        # Fidelity check on 8q subcircuit
        qc_sub_orig = extract_subcircuit(qc, list(range(8)))
        qc_sub_bqs = extract_subcircuit(qc_bqs, list(range(8)))
        fid = statevector_fidelity(qc_sub_orig, qc_sub_bqs)
        print(f"Fidelity (8q subcircuit): {fid:.6f}" if fid else "Fidelity: ERROR")

        return {
            "orig": stats_orig,
            "qiskit_opt3": stats_qk3,
            "qiskit_approx": stats_qka,
            "bqskit_level2": stats_bqs,
            "fidelity": fid,
            "time": t_compile,
            "reduction": reduction_bqs,
        }

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    if not BQSKIT_AVAILABLE:
        print("ERROR: BQSKit not installed")
        return

    print("=" * 70)
    print("  BQSKIT OPTIMIZATION LEVEL 2 (MEDIUM) TEST")
    print("=" * 70)
    print("\nTesting optimization_level=2 on all three circuits.")
    print("If level 2 still shows inflation, BQSKit is not viable.\n")

    results = {}
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue
        results[name] = test_circuit(name, filepath)

    # Summary
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"\n{'Circuit':<25} {'Original':>8} {'Qiskit-3':>9} {'Qiskit-A':>9} {'BQSKit-2':>9} {'Fid(8q)':>9}")
    print("-" * 83)

    valid_count = 0
    for name, result in results.items():
        if result is None:
            print(f"{name:<25} {'FAILED':>8}")
            continue

        orig = result['orig']['total']
        qk3 = result['qiskit_opt3']['total']
        qka = result['qiskit_approx']['total']
        bqs = result['bqskit_level2']['total']
        fid = result['fidelity']

        qk3_pct = (orig - qk3) / orig * 100
        qka_pct = (orig - qka) / orig * 100
        bqs_pct = (orig - bqs) / orig * 100

        fid_str = f"{fid:.4f}" if fid else "ERROR"

        status = "✓" if bqs_pct > 0 and fid and fid > 0.99 else "✗"
        if bqs_pct > 0 and fid and fid > 0.99:
            valid_count += 1

        print(f"{name:<25} {orig:>8} {qk3}({qk3_pct:+.0f}%) {qka}({qka_pct:+.0f}%) {bqs}({bqs_pct:+.0f}%) {status} {fid_str:>9}")

    print(f"\n{'='*70}")
    print(f"  VERDICT")
    print(f"{'='*70}")

    if valid_count > 0:
        print(f"\n✓ BQSKit level 2 achieved {valid_count}/3 valid optimizations")
        print("  (reduction > 0% AND fidelity > 0.99)")
        print("\n  BQSKit may be viable with optimization_level=2")
    else:
        print("\n✗ BQSKit level 2 failed on all circuits")
        print("  (gate inflation OR low fidelity)")
        print("\n  CONCLUSION: BQSKit is NOT SUITABLE for peaked circuits")
        print("  at any practical optimization level (1-2).")


if __name__ == "__main__":
    main()
