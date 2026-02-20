"""
14_bqskit_optimization.py — BQSKit numerical synthesis for peaked circuits

BQSKit (Berkeley Quantum Synthesis Toolkit) uses numerical optimization
instead of symbolic rewriting. This may work better for peaked circuits
with high non-Clifford density (90-98%).

Tests:
1. 8-qubit subcircuit synthesis + QCEC verification (<5 sec)
2. Full circuit synthesis (P6, P9, P10)
3. Comparison with Qiskit baselines (opt_level=3, approx=0.999)

BQSKit pipeline: Partitioning → Synthesis → Instantiation
- QSearch (≤4q optimal), LEAP (≤6q), QFAST (≤8q), QUEST (>8q approx)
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
    from bqskit.compiler import Compiler
    BQSKIT_AVAILABLE = True
except ImportError:
    print("ERROR: bqskit not installed. Run: uv add bqskit")
    BQSKIT_AVAILABLE = False

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}


def analyze_circuit(qc, label=""):
    """Print analysis of a circuit."""
    ops = qc.count_ops()
    total = sum(ops.values())
    depth = qc.depth()

    one_q = sum(c for g, c in ops.items() if g in ("u", "u3", "u2", "u1", "rz", "rx", "ry", "h", "s", "t", "sdg", "tdg", "id", "x", "y", "z"))
    two_q = sum(c for g, c in ops.items() if g in ("cz", "cx", "cnot", "rzz", "cphase", "swap"))

    print(f"  {label}")
    print(f"    Total gates: {total}, Depth: {depth}")
    print(f"    1Q: {one_q}, 2Q: {two_q}")
    print(f"    Gate types: {dict(ops)}")
    return {"total": total, "depth": depth, "1q": one_q, "2q": two_q, "ops": dict(ops)}


def extract_subcircuit(qc, qubit_indices):
    """Extract gates acting only on the given qubit indices."""
    sub_qc = QuantumCircuit(len(qubit_indices))
    idx_set = set(qubit_indices)
    idx_map = {q: i for i, q in enumerate(qubit_indices)}

    for instruction in qc.data:
        gate = instruction.operation
        qubits = [qc.find_bit(q).index for q in instruction.qubits]

        # Only include gates where ALL qubits are in our subset
        if all(q in idx_set for q in qubits):
            mapped_qubits = [idx_map[q] for q in qubits]
            sub_qc.append(gate, mapped_qubits)

    return sub_qc


def check_qcec(qc_orig, qc_opt, label=""):
    """Use MQT QCEC for formal equivalence checking."""
    try:
        from mqt import qcec
        print(f"\n  QCEC verification: {label}")
        start = time.time()
        result = qcec.verify(qc_orig, qc_opt)
        t = time.time() - start
        print(f"    Result: {result.equivalence}")
        print(f"    Time: {t:.2f}s")
        return str(result.equivalence)
    except Exception as e:
        print(f"    QCEC ERROR: {e}")
        return f"error: {e}"


def statevector_fidelity(qc_orig, qc_opt, label=""):
    """Compute exact statevector fidelity."""
    print(f"\n  Statevector fidelity: {label}")
    try:
        sv1 = Statevector.from_instruction(qc_orig)
        sv2 = Statevector.from_instruction(qc_opt)
        fid = state_fidelity(sv1, sv2)
        print(f"    Fidelity: {fid:.10f}")
        return fid
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


def bqskit_optimize(qc, label="", optimization_level=1):
    """Optimize circuit using BQSKit.

    Args:
        qc: Qiskit QuantumCircuit
        label: Description for logging
        optimization_level: BQSKit optimization level (0-4)
            0: Minimal optimization
            1: Light optimization (default, ~10s for small circuits)
            2: Medium optimization
            3: Heavy optimization
            4: Very heavy optimization

    Returns:
        Optimized Qiskit QuantumCircuit
    """
    if not BQSKIT_AVAILABLE:
        raise ImportError("BQSKit not available")

    print(f"\n  BQSKit compilation: {label}")
    print(f"    Optimization level: {optimization_level}")

    # Convert Qiskit → BQSKit
    # Save to temp QASM file
    temp_file = "/tmp/bqskit_input.qasm"
    from qiskit import qasm2
    qasm2.dump(qc, temp_file)

    start = time.time()

    # Load into BQSKit and compile
    bqs_circuit = Circuit.from_file(temp_file)
    print(f"    Input: {bqs_circuit.num_qudits}q, {bqs_circuit.num_operations} gates")

    # Run BQSKit compilation
    compiled = compile(bqs_circuit, optimization_level=optimization_level)

    t_compile = time.time() - start
    print(f"    Output: {compiled.num_qudits}q, {compiled.num_operations} gates")
    print(f"    Compilation time: {t_compile:.2f}s")

    # Convert back to Qiskit via QASM
    temp_out = "/tmp/bqskit_output.qasm"
    compiled.save(temp_out)
    qc_opt = QuantumCircuit.from_qasm_file(temp_out)

    # Clean up temp files
    import os
    os.remove(temp_file)
    os.remove(temp_out)

    return qc_opt, t_compile


def run_subcircuit_experiment(qc, name, num_qubits=8):
    """Extract subcircuit, optimize with BQSKit, verify with QCEC.

    This establishes that BQSKit produces equivalent circuits on peaked structure.
    """
    print(f"\n{'─'*70}")
    print(f"  SUBCIRCUIT EXPERIMENT: {name} ({num_qubits} qubits)")
    print(f"{'─'*70}")

    # Extract subcircuit
    qubit_indices = list(range(num_qubits))
    qc_sub = extract_subcircuit(qc, qubit_indices)

    print(f"\nOriginal subcircuit ({num_qubits}q):")
    stats_orig = analyze_circuit(qc_sub, f"{name} subcircuit")

    # Qiskit baseline
    print(f"\n--- Qiskit opt_level=3 baseline ---")
    basis = list(set(qc_sub.count_ops()))
    qc_qiskit = transpile(qc_sub, basis_gates=basis, optimization_level=3)
    stats_qiskit = analyze_circuit(qc_qiskit, "Qiskit opt=3")

    qcec_qiskit = check_qcec(qc_sub, qc_qiskit, "Qiskit vs original")
    fid_qiskit = statevector_fidelity(qc_sub, qc_qiskit, "Qiskit vs original")

    # BQSKit optimization (level 1 - light, fast)
    print(f"\n--- BQSKit optimization_level=1 ---")
    qc_bqskit, t_bqskit = bqskit_optimize(qc_sub, f"{name} subcircuit", optimization_level=1)
    stats_bqskit = analyze_circuit(qc_bqskit, "BQSKit opt=1")

    qcec_bqskit = check_qcec(qc_sub, qc_bqskit, "BQSKit vs original")
    fid_bqskit = statevector_fidelity(qc_sub, qc_bqskit, "BQSKit vs original")

    # Summary
    orig_gates = stats_orig["total"]
    qiskit_reduction = (orig_gates - stats_qiskit["total"]) / orig_gates * 100
    bqskit_reduction = (orig_gates - stats_bqskit["total"]) / orig_gates * 100

    print(f"\n  SUBCIRCUIT SUMMARY ({name}, {num_qubits}q):")
    print(f"    Original: {orig_gates} gates")
    print(f"    Qiskit opt=3: {stats_qiskit['total']} gates ({qiskit_reduction:+.1f}%)")
    print(f"    BQSKit opt=1: {stats_bqskit['total']} gates ({bqskit_reduction:+.1f}%)")
    print(f"    QCEC: Qiskit={qcec_qiskit}, BQSKit={qcec_bqskit}")
    print(f"    Fidelity: Qiskit={fid_qiskit:.6f}, BQSKit={fid_bqskit:.6f}")

    return {
        "orig": stats_orig,
        "qiskit": stats_qiskit,
        "bqskit": stats_bqskit,
        "qcec_qiskit": qcec_qiskit,
        "qcec_bqskit": qcec_bqskit,
        "fid_qiskit": fid_qiskit,
        "fid_bqskit": fid_bqskit,
        "time_bqskit": t_bqskit,
    }


def run_full_circuit_experiment(qc, name):
    """Run BQSKit on full circuit and compare with baselines."""
    print(f"\n{'='*70}")
    print(f"  FULL CIRCUIT EXPERIMENT: {name}")
    print(f"{'='*70}")

    print(f"\nOriginal circuit:")
    stats_orig = analyze_circuit(qc, name)

    # Qiskit baselines
    basis = list(set(qc.count_ops()))

    print(f"\n--- Qiskit opt_level=3 baseline ---")
    start = time.time()
    qc_qiskit_opt3 = transpile(qc, basis_gates=basis, optimization_level=3)
    t_qiskit_opt3 = time.time() - start
    print(f"  Time: {t_qiskit_opt3:.2f}s")
    stats_qiskit_opt3 = analyze_circuit(qc_qiskit_opt3, "Qiskit opt=3")

    print(f"\n--- Qiskit approx=0.999 baseline ---")
    start = time.time()
    qc_qiskit_approx = transpile(qc, basis_gates=basis, optimization_level=3, approximation_degree=0.999)
    t_qiskit_approx = time.time() - start
    print(f"  Time: {t_qiskit_approx:.2f}s")
    stats_qiskit_approx = analyze_circuit(qc_qiskit_approx, "Qiskit approx=0.999")

    # BQSKit optimization (level 1 for speed)
    print(f"\n--- BQSKit optimization_level=1 ---")
    try:
        qc_bqskit, t_bqskit = bqskit_optimize(qc, name, optimization_level=1)
        stats_bqskit = analyze_circuit(qc_bqskit, "BQSKit opt=1")
        bqskit_success = True
    except Exception as e:
        print(f"  BQSKit ERROR: {e}")
        stats_bqskit = None
        t_bqskit = None
        bqskit_success = False

    # Summary table
    orig_gates = stats_orig["total"]
    print(f"\n  FULL CIRCUIT SUMMARY ({name}):")
    print(f"    Original: {orig_gates} gates, depth {stats_orig['depth']}")

    qiskit_opt3_reduction = (orig_gates - stats_qiskit_opt3["total"]) / orig_gates * 100
    print(f"    Qiskit opt=3: {stats_qiskit_opt3['total']} gates ({qiskit_opt3_reduction:+.1f}%), {t_qiskit_opt3:.2f}s")

    qiskit_approx_reduction = (orig_gates - stats_qiskit_approx["total"]) / orig_gates * 100
    print(f"    Qiskit approx=0.999: {stats_qiskit_approx['total']} gates ({qiskit_approx_reduction:+.1f}%), {t_qiskit_approx:.2f}s")

    if bqskit_success:
        bqskit_reduction = (orig_gates - stats_bqskit["total"]) / orig_gates * 100
        print(f"    BQSKit opt=1: {stats_bqskit['total']} gates ({bqskit_reduction:+.1f}%), {t_bqskit:.2f}s")
    else:
        print(f"    BQSKit opt=1: FAILED")

    # Fidelity check on 8-qubit subcircuit
    if bqskit_success:
        print(f"\n  Fidelity verification (8q subcircuit):")
        qc_sub_orig = extract_subcircuit(qc, list(range(8)))
        qc_sub_bqskit = extract_subcircuit(qc_bqskit, list(range(8)))
        fid = statevector_fidelity(qc_sub_orig, qc_sub_bqskit, "BQSKit vs original (8q)")
    else:
        fid = None

    return {
        "orig": stats_orig,
        "qiskit_opt3": stats_qiskit_opt3,
        "qiskit_approx": stats_qiskit_approx,
        "bqskit": stats_bqskit if bqskit_success else None,
        "time_qiskit_opt3": t_qiskit_opt3,
        "time_qiskit_approx": t_qiskit_approx,
        "time_bqskit": t_bqskit if bqskit_success else None,
        "fid_bqskit_8q": fid,
    }


def main():
    if not BQSKIT_AVAILABLE:
        print("ERROR: BQSKit not installed. Exiting.")
        return

    print("=" * 70)
    print("  BQSKIT NUMERICAL SYNTHESIS EXPERIMENTS")
    print("=" * 70)
    print("\nBQSKit uses numerical optimization instead of symbolic rewriting.")
    print("Goal: Handle high non-Clifford density (90-98%) better than PyZX/TKET")

    all_results = {}

    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue

        qc = QuantumCircuit.from_qasm_file(filepath)

        # Phase 1: 8-qubit subcircuit with QCEC verification
        subcircuit_results = run_subcircuit_experiment(qc, name, num_qubits=8)

        # Phase 2: Full circuit optimization
        full_results = run_full_circuit_experiment(qc, name)

        all_results[name] = {
            "subcircuit": subcircuit_results,
            "full": full_results,
        }

    # Final summary table
    print(f"\n\n{'='*70}")
    print(f"  FINAL SUMMARY: BQSKit vs Qiskit Baselines")
    print(f"{'='*70}")
    print(f"\n8-Qubit Subcircuit Results:")
    print(f"{'Circuit':<22} {'Original':>8} {'Qiskit':>8} {'BQSKit':>8} {'QCEC BQS':>12} {'Fid BQS':>10}")
    print("-" * 82)

    for name, results in all_results.items():
        sub = results["subcircuit"]
        orig = sub["orig"]["total"]
        qiskit = sub["qiskit"]["total"]
        bqskit = sub["bqskit"]["total"]
        qcec = sub["qcec_bqskit"]
        fid = sub["fid_bqskit"]
        fid_str = f"{fid:.6f}" if fid is not None else "N/A"
        print(f"{name:<22} {orig:>8} {qiskit:>8} {bqskit:>8} {qcec:>12} {fid_str:>10}")

    print(f"\n\nFull Circuit Results:")
    print(f"{'Circuit':<22} {'Original':>8} {'Qiskit-3':>9} {'Qiskit-A':>9} {'BQSKit':>8} {'Fid 8q':>8}")
    print("-" * 78)

    for name, results in all_results.items():
        full = results["full"]
        orig = full["orig"]["total"]
        qiskit_opt3 = full["qiskit_opt3"]["total"]
        qiskit_approx = full["qiskit_approx"]["total"]

        qiskit_opt3_pct = (orig - qiskit_opt3) / orig * 100
        qiskit_approx_pct = (orig - qiskit_approx) / orig * 100

        if full["bqskit"] is not None:
            bqskit = full["bqskit"]["total"]
            bqskit_pct = (orig - bqskit) / orig * 100
            bqskit_str = f"{bqskit}({bqskit_pct:+.0f}%)"
        else:
            bqskit_str = "FAILED"

        fid = full["fid_bqskit_8q"]
        fid_str = f"{fid:.4f}" if fid is not None else "N/A"

        print(f"{name:<22} {orig:>8} {qiskit_opt3}({qiskit_opt3_pct:+.0f}%) {qiskit_approx}({qiskit_approx_pct:+.0f}%) {bqskit_str:>8} {fid_str:>8}")

    print(f"\n{'='*70}")
    print("Legend:")
    print("  Qiskit-3: optimization_level=3")
    print("  Qiskit-A: optimization_level=3, approximation_degree=0.999")
    print("  BQSKit: optimization_level=1 (light optimization)")
    print("  Fid 8q: Statevector fidelity on 8-qubit subcircuit")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
