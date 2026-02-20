"""
15_bqskit_optimization_levels.py — BQSKit optimization level sweep

Tests BQSKit optimization levels 1-4 to determine if higher optimization
can overcome the gate inflation observed at level 1.

Optimization levels:
- 0: Minimal (synthesis only, no optimization)
- 1: Light (~10s for small circuits) ← tested in 14_bqskit_optimization.py
- 2: Medium (~30s-1min)
- 3: Heavy (~2-5min)
- 4: Very heavy (~5-15min)

Strategy: Test on P6 first. If level 3-4 shows improvement, extend to P9/P10.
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


def analyze_circuit(qc, label=""):
    """Print analysis of a circuit."""
    ops = qc.count_ops()
    total = sum(ops.values())
    depth = qc.depth()

    one_q = sum(c for g, c in ops.items() if g in ("u", "u3", "u2", "u1", "rz", "rx", "ry", "h", "s", "t", "sdg", "tdg", "id", "x", "y", "z"))
    two_q = sum(c for g, c in ops.items() if g in ("cz", "cx", "cnot", "rzz", "cphase", "swap"))

    print(f"  {label}")
    print(f"    Total gates: {total}, Depth: {depth}, 1Q: {one_q}, 2Q: {two_q}")
    return {"total": total, "depth": depth, "1q": one_q, "2q": two_q, "ops": dict(ops)}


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


def statevector_fidelity(qc_orig, qc_opt, label=""):
    """Compute exact statevector fidelity."""
    try:
        sv1 = Statevector.from_instruction(qc_orig)
        sv2 = Statevector.from_instruction(qc_opt)
        fid = state_fidelity(sv1, sv2)
        return fid
    except Exception as e:
        print(f"    Fidelity ERROR: {e}")
        return None


def bqskit_optimize(qc, optimization_level=1):
    """Optimize circuit using BQSKit."""
    if not BQSKIT_AVAILABLE:
        raise ImportError("BQSKit not available")

    # Convert Qiskit → BQSKit
    temp_file = "/tmp/bqskit_input.qasm"
    from qiskit import qasm2
    qasm2.dump(qc, temp_file)

    start = time.time()

    # Load into BQSKit and compile
    bqs_circuit = Circuit.from_file(temp_file)
    compiled = compile(bqs_circuit, optimization_level=optimization_level)
    t_compile = time.time() - start

    # Convert back to Qiskit via QASM
    temp_out = "/tmp/bqskit_output.qasm"
    compiled.save(temp_out)
    qc_opt = QuantumCircuit.from_qasm_file(temp_out)

    # Clean up temp files
    os.remove(temp_file)
    os.remove(temp_out)

    return qc_opt, t_compile


def test_optimization_levels(circuit_name, circuit_path, levels=[1, 2, 3, 4]):
    """Test multiple BQSKit optimization levels on a circuit."""
    print(f"\n{'='*70}")
    print(f"  OPTIMIZATION LEVEL SWEEP: {circuit_name}")
    print(f"{'='*70}")

    qc = QuantumCircuit.from_qasm_file(circuit_path)
    print(f"\nOriginal circuit: {qc.num_qubits}q")
    stats_orig = analyze_circuit(qc, circuit_name)

    # Qiskit baselines for comparison
    basis = list(set(qc.count_ops()))
    qc_qiskit_opt3 = transpile(qc, basis_gates=basis, optimization_level=3)
    stats_qiskit_opt3 = analyze_circuit(qc_qiskit_opt3, "Qiskit opt=3 (baseline)")

    qc_qiskit_approx = transpile(qc, basis_gates=basis, optimization_level=3, approximation_degree=0.999)
    stats_qiskit_approx = analyze_circuit(qc_qiskit_approx, "Qiskit approx=0.999 (baseline)")

    results = {
        "orig": stats_orig,
        "qiskit_opt3": stats_qiskit_opt3,
        "qiskit_approx": stats_qiskit_approx,
    }

    # Test each BQSKit optimization level
    for level in levels:
        print(f"\n{'─'*70}")
        print(f"  BQSKit optimization_level={level}")
        print(f"{'─'*70}")

        try:
            qc_bqskit, t_compile = bqskit_optimize(qc, optimization_level=level)
            print(f"  Compilation time: {t_compile:.2f}s")
            stats_bqskit = analyze_circuit(qc_bqskit, f"BQSKit opt={level}")

            # Fidelity check on 8-qubit subcircuit
            qc_sub_orig = extract_subcircuit(qc, list(range(8)))
            qc_sub_bqskit = extract_subcircuit(qc_bqskit, list(range(8)))
            fid = statevector_fidelity(qc_sub_orig, qc_sub_bqskit)
            print(f"  Fidelity (8q subcircuit): {fid:.6f}" if fid else "  Fidelity: ERROR")

            results[f"bqskit_opt{level}"] = {
                **stats_bqskit,
                "time": t_compile,
                "fidelity_8q": fid,
            }

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results[f"bqskit_opt{level}"] = None

    return results


def print_summary(all_results):
    """Print comparison table."""
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY: BQSKit Optimization Level Comparison")
    print(f"{'='*70}")

    for circuit_name, results in all_results.items():
        print(f"\n{circuit_name}:")
        print(f"{'Method':<25} {'Gates':>8} {'2Q':>6} {'Depth':>6} {'Time':>8} {'Fid(8q)':>9}")
        print("-" * 76)

        orig = results["orig"]
        print(f"{'Original':<25} {orig['total']:>8} {orig['2q']:>6} {orig['depth']:>6} {'—':>8} {'—':>9}")

        # Qiskit baselines
        qk3 = results["qiskit_opt3"]
        reduction_qk3 = (orig['total'] - qk3['total']) / orig['total'] * 100
        print(f"{'Qiskit opt=3':<25} {qk3['total']:>8} {qk3['2q']:>6} {qk3['depth']:>6} {'<1s':>8} {'1.0':>9}")

        qka = results["qiskit_approx"]
        reduction_qka = (orig['total'] - qka['total']) / orig['total'] * 100
        print(f"{'Qiskit approx=0.999':<25} {qka['total']:>8} {qka['2q']:>6} {qka['depth']:>6} {'<1s':>8} {'1.0':>9}")

        # BQSKit levels
        for level in [1, 2, 3, 4]:
            key = f"bqskit_opt{level}"
            if key in results and results[key] is not None:
                bqs = results[key]
                fid_str = f"{bqs['fidelity_8q']:.4f}" if bqs['fidelity_8q'] else "ERROR"
                time_str = f"{bqs['time']:.1f}s"
                print(f"{'BQSKit opt=' + str(level):<25} {bqs['total']:>8} {bqs['2q']:>6} {bqs['depth']:>6} {time_str:>8} {fid_str:>9}")
            elif key in results:
                print(f"{'BQSKit opt=' + str(level):<25} {'FAILED':>8}")

        # Print percentage changes
        print(f"\n  Gate count changes vs original:")
        print(f"    Qiskit opt=3: {reduction_qk3:+.1f}%")
        print(f"    Qiskit approx=0.999: {reduction_qka:+.1f}%")
        for level in [1, 2, 3, 4]:
            key = f"bqskit_opt{level}"
            if key in results and results[key] is not None:
                bqs = results[key]
                reduction = (orig['total'] - bqs['total']) / orig['total'] * 100
                status = "✓" if reduction > 0 and bqs['fidelity_8q'] and bqs['fidelity_8q'] > 0.99 else "✗"
                print(f"    BQSKit opt={level}: {reduction:+.1f}% {status}")


def main():
    if not BQSKIT_AVAILABLE:
        print("ERROR: BQSKit not installed. Exiting.")
        return

    print("=" * 70)
    print("  BQSKIT OPTIMIZATION LEVEL SWEEP")
    print("=" * 70)
    print("\nTesting optimization levels 1-4 to find if higher optimization")
    print("can overcome gate inflation observed at level 1.")
    print("\nStarting with P6 (most optimizable circuit)...")

    all_results = {}

    # Test P6 first
    print("\n" + "=" * 70)
    print("  PHASE 1: P6 (Low Hill) - 60 qubits")
    print("=" * 70)
    p6_results = test_optimization_levels(
        "P6_low_hill",
        os.path.join(CIRCUIT_DIR, "P6_low_hill.qasm"),
        levels=[1, 2, 3, 4]
    )
    all_results["P6_low_hill"] = p6_results

    # Check if P6 shows promise at higher levels
    p6_orig = p6_results["orig"]["total"]
    best_level = None
    best_reduction = -float('inf')

    for level in [1, 2, 3, 4]:
        key = f"bqskit_opt{level}"
        if key in p6_results and p6_results[key] is not None:
            bqs = p6_results[key]
            reduction = (p6_orig - bqs['total']) / p6_orig * 100
            if bqs['fidelity_8q'] and bqs['fidelity_8q'] > 0.99 and reduction > best_reduction:
                best_reduction = reduction
                best_level = level

    print(f"\n{'='*70}")
    print(f"  P6 ANALYSIS")
    print(f"{'='*70}")
    if best_level and best_reduction > 0:
        print(f"✓ Best valid result: optimization_level={best_level}, {best_reduction:+.1f}% reduction")
        print(f"  Proceeding to test level {best_level} on P9 and P10...")
        test_p9_p10 = True
        use_level = best_level
    else:
        print("✗ No optimization level achieved valid reduction on P6")
        print("  All levels either inflated gates or produced low fidelity")
        print("  Testing level 3 on P9/P10 anyway for completeness...")
        test_p9_p10 = True
        use_level = 3

    # Test P9 and P10 with best/selected level
    if test_p9_p10:
        print(f"\n{'='*70}")
        print(f"  PHASE 2: P9 & P10 with optimization_level={use_level}")
        print(f"{'='*70}")

        p9_results = test_optimization_levels(
            "P9_grand_summit",
            os.path.join(CIRCUIT_DIR, "P9_grand_summit.qasm"),
            levels=[use_level]
        )
        all_results["P9_grand_summit"] = p9_results

        p10_results = test_optimization_levels(
            "P10_eternal_mountain",
            os.path.join(CIRCUIT_DIR, "P10_eternal_mountain.qasm"),
            levels=[use_level]
        )
        all_results["P10_eternal_mountain"] = p10_results

    # Final summary
    print_summary(all_results)

    # Final verdict
    print(f"\n{'='*70}")
    print(f"  FINAL VERDICT")
    print(f"{'='*70}")

    valid_optimizations = []
    for circuit_name, results in all_results.items():
        orig = results["orig"]["total"]
        for level in [1, 2, 3, 4]:
            key = f"bqskit_opt{level}"
            if key in results and results[key] is not None:
                bqs = results[key]
                reduction = (orig - bqs['total']) / orig * 100
                if reduction > 0 and bqs['fidelity_8q'] and bqs['fidelity_8q'] > 0.99:
                    valid_optimizations.append((circuit_name, level, reduction, bqs['fidelity_8q']))

    if valid_optimizations:
        print("\n✓ Valid optimizations found:")
        for circuit, level, reduction, fid in valid_optimizations:
            print(f"  {circuit}: level={level}, reduction={reduction:.1f}%, fidelity={fid:.4f}")
        print("\nBQSKit may be viable with careful level selection.")
    else:
        print("\n✗ NO valid optimizations found across all levels and circuits.")
        print("  BQSKit consistently produces gate inflation or low fidelity.")
        print("  Conclusion: BQSKit is NOT SUITABLE for peaked circuits.")


if __name__ == "__main__":
    main()
