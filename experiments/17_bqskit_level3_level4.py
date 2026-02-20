"""
17_bqskit_level3_level4.py — BQSKit optimization levels 3 & 4 extended tests

Tests optimization levels 3 (Heavy) and 4 (Very Heavy) with 30-minute timeout each.

Context:
- Level 1: P6 +127%, P9 +43%, P10 +45% (F~0.002-0.006)
- Level 2: P6 +52%, P9 +8%, P10 +9% (F~0.0006-0.002, WORSE fidelity)

Question: Do very aggressive optimization levels overcome gate inflation and fidelity issues?

Strategy:
- Test ONE circuit-level pair at a time (sequential)
- 30-minute timeout per optimization
- Progress indicators every 60 seconds
- Start with P6 (most likely to complete), then P9/P10 if time permits
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.compiler import transpile
from qiskit.quantum_info import Statevector, state_fidelity
import time
import os
import warnings
import signal
import threading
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

# Timeout for each optimization run (30 minutes)
TIMEOUT_SECONDS = 30 * 60  # 1800 seconds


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


class ProgressTracker:
    """Print progress every minute to show optimizer is running."""
    def __init__(self, label, timeout_seconds):
        self.label = label
        self.timeout_seconds = timeout_seconds
        self.start_time = time.time()
        self.stop_flag = threading.Event()
        self.thread = None

    def _print_progress(self):
        """Background thread that prints progress."""
        while not self.stop_flag.wait(60):  # Check every 60 seconds
            elapsed = time.time() - self.start_time
            remaining = self.timeout_seconds - elapsed
            print(f"  [{self.label}] {elapsed/60:.1f} min elapsed, {remaining/60:.1f} min remaining...")

    def start(self):
        """Start progress tracking."""
        self.thread = threading.Thread(target=self._print_progress, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop progress tracking."""
        self.stop_flag.set()
        if self.thread:
            self.thread.join(timeout=1)


def bqskit_optimize_with_timeout(qc, optimization_level, timeout_seconds=TIMEOUT_SECONDS):
    """Optimize circuit using BQSKit with timeout tracking.

    Note: BQSKit compile() doesn't have explicit timeout parameter.
    We track elapsed time and report if it exceeds timeout.
    """
    from qiskit import qasm2
    temp_file = "/tmp/bqskit_input.qasm"
    qasm2.dump(qc, temp_file)

    tracker = ProgressTracker(f"BQSKit opt={optimization_level}", timeout_seconds)
    tracker.start()

    start = time.time()
    timeout_exceeded = False

    try:
        bqs_circuit = Circuit.from_file(temp_file)
        compiled = compile(bqs_circuit, optimization_level=optimization_level)
        t_compile = time.time() - start

        if t_compile > timeout_seconds:
            timeout_exceeded = True
            print(f"  WARNING: Compilation exceeded timeout ({t_compile:.1f}s > {timeout_seconds}s)")

        temp_out = "/tmp/bqskit_output.qasm"
        compiled.save(temp_out)
        qc_opt = QuantumCircuit.from_qasm_file(temp_out)

        os.remove(temp_file)
        os.remove(temp_out)

        tracker.stop()
        return qc_opt, t_compile, timeout_exceeded

    except Exception as e:
        tracker.stop()
        os.remove(temp_file)
        raise e


def test_single_circuit_single_level(circuit_name, filepath, opt_level):
    """Test a single optimization level on a single circuit with extended timeout."""

    print(f"\n{'='*70}")
    print(f"  {circuit_name} — BQSKit optimization_level={opt_level}")
    print(f"{'='*70}")
    print(f"  Timeout: {TIMEOUT_SECONDS/60:.0f} minutes")

    # Load circuit
    qc = QuantumCircuit.from_qasm_file(filepath)
    stats_orig = analyze_circuit(qc)
    print(f"\nOriginal: {stats_orig['total']} gates, {stats_orig['2q']} 2Q, depth {stats_orig['depth']}")

    # Qiskit baselines (for comparison)
    basis = list(set(qc.count_ops()))

    print(f"\n--- Qiskit baselines (for reference) ---")
    qc_qk3 = transpile(qc, basis_gates=basis, optimization_level=3)
    stats_qk3 = analyze_circuit(qc_qk3)
    reduction_qk3 = (stats_orig['total'] - stats_qk3['total']) / stats_orig['total'] * 100
    print(f"Qiskit opt=3: {stats_qk3['total']} gates ({reduction_qk3:+.1f}%)")

    qc_qka = transpile(qc, basis_gates=basis, optimization_level=3, approximation_degree=0.999)
    stats_qka = analyze_circuit(qc_qka)
    reduction_qka = (stats_orig['total'] - stats_qka['total']) / stats_orig['total'] * 100
    print(f"Qiskit approx=0.999: {stats_qka['total']} gates ({reduction_qka:+.1f}%)")

    # BQSKit optimization with timeout
    print(f"\n--- BQSKit optimization_level={opt_level} (timeout={TIMEOUT_SECONDS/60:.0f}min) ---")

    try:
        qc_bqs, t_compile, timeout_exceeded = bqskit_optimize_with_timeout(qc, opt_level, TIMEOUT_SECONDS)

        stats_bqs = analyze_circuit(qc_bqs)
        reduction_bqs = (stats_orig['total'] - stats_bqs['total']) / stats_orig['total'] * 100

        print(f"\nTime: {t_compile:.1f}s ({t_compile/60:.1f} min)")
        if timeout_exceeded:
            print(f"STATUS: ⚠️  TIMEOUT EXCEEDED")
        else:
            print(f"STATUS: ✓ Completed within timeout")

        print(f"Gates: {stats_bqs['total']} ({reduction_bqs:+.1f}%)")
        print(f"2Q gates: {stats_bqs['2q']}")
        print(f"Depth: {stats_bqs['depth']}")

        # Fidelity check on 8q subcircuit
        print(f"\n--- Fidelity verification (8q subcircuit) ---")
        qc_sub_orig = extract_subcircuit(qc, list(range(8)))
        qc_sub_bqs = extract_subcircuit(qc_bqs, list(range(8)))
        fid = statevector_fidelity(qc_sub_orig, qc_sub_bqs)

        if fid is not None:
            print(f"Fidelity: {fid:.6f}")
            if fid > 0.99:
                print(f"STATUS: ✓ High fidelity (F > 0.99)")
            else:
                print(f"STATUS: ✗ Low fidelity (F < 0.99)")
        else:
            print(f"Fidelity: ERROR")

        return {
            "circuit": circuit_name,
            "opt_level": opt_level,
            "orig": stats_orig,
            "qiskit_opt3": stats_qk3,
            "qiskit_approx": stats_qka,
            "bqskit": stats_bqs,
            "fidelity": fid,
            "time": t_compile,
            "timeout_exceeded": timeout_exceeded,
            "reduction": reduction_bqs,
            "success": True,
        }

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return {
            "circuit": circuit_name,
            "opt_level": opt_level,
            "success": False,
            "error": str(e),
        }


def main():
    if not BQSKIT_AVAILABLE:
        print("ERROR: BQSKit not installed")
        return

    print("=" * 70)
    print("  BQSKIT OPTIMIZATION LEVELS 3 & 4 EXTENDED TESTS")
    print("=" * 70)
    print(f"\nTimeout per optimization: {TIMEOUT_SECONDS/60:.0f} minutes")
    print("\nContext:")
    print("  Level 1: Gate inflation +43% to +127%, fidelity ~0.002-0.006")
    print("  Level 2: Gate inflation +8% to +52%, fidelity ~0.0006-0.002 (WORSE)")
    print("\nQuestion: Do levels 3/4 overcome these issues?\n")

    # Test matrix: sequential execution
    # Start with P6 (most likely to complete), then expand if time permits
    test_matrix = [
        ("P6_low_hill", 3),      # P6 level 3
        ("P6_low_hill", 4),      # P6 level 4
        ("P9_grand_summit", 3),  # P9 level 3 (if P6 completes reasonably)
        ("P9_grand_summit", 4),  # P9 level 4
        ("P10_eternal_mountain", 3),  # P10 level 3 (stretch goal)
        ("P10_eternal_mountain", 4),  # P10 level 4 (stretch goal)
    ]

    results = []
    total_start = time.time()

    for circuit_name, opt_level in test_matrix:
        filepath = os.path.join(CIRCUIT_DIR, CIRCUITS[circuit_name])

        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue

        print(f"\n\n{'#'*70}")
        print(f"# Starting: {circuit_name}, optimization_level={opt_level}")
        print(f"# Total elapsed: {(time.time() - total_start)/60:.1f} min")
        print(f"{'#'*70}")

        result = test_single_circuit_single_level(circuit_name, filepath, opt_level)
        results.append(result)

        # Early stopping logic: if this run failed or timeout exceeded, consider stopping
        if not result['success']:
            print(f"\n⚠️  Run failed for {circuit_name} level {opt_level}")
            print(f"   Consider stopping here to save time.")
            # Continue anyway to collect all data we can get
        elif result.get('timeout_exceeded', False):
            print(f"\n⚠️  Timeout exceeded for {circuit_name} level {opt_level}")
            print(f"   Higher levels may be impractical.")
            # Continue anyway

        # If P6 level 3 took >20 minutes, skip level 4 tests
        if circuit_name == "P6_low_hill" and opt_level == 3:
            if result.get('time', 0) > 1200:  # 20 minutes
                print(f"\n⚠️  P6 level 3 took {result['time']/60:.1f} min (>20 min)")
                print(f"   Skipping higher levels to save time.")
                break

    # Summary table
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY: BQSKit Levels 3 & 4")
    print(f"{'='*70}")
    print(f"\nTotal runtime: {(time.time() - total_start)/60:.1f} minutes")
    print(f"\nResults:")
    print(f"\n{'Circuit':<22} {'Level':>5} {'Original':>8} {'BQSKit':>9} {'Fid(8q)':>9} {'Time(min)':>9} {'Status':>10}")
    print("-" * 92)

    valid_count = 0
    timeout_count = 0
    for result in results:
        if not result['success']:
            print(f"{result['circuit']:<22} {result['opt_level']:>5} {'FAILED':>8}")
            continue

        circuit = result['circuit']
        level = result['opt_level']
        orig = result['orig']['total']
        bqs = result['bqskit']['total']
        fid = result['fidelity']
        t = result['time']

        reduction = (orig - bqs) / orig * 100

        fid_str = f"{fid:.4f}" if fid else "ERROR"
        time_str = f"{t/60:.1f}"

        # Status: check both reduction and fidelity
        if reduction > 0 and fid and fid > 0.99:
            status = "✓ VALID"
            valid_count += 1
        else:
            status = "✗ INVALID"

        if result.get('timeout_exceeded', False):
            status = "⚠️  TIMEOUT"
            timeout_count += 1

        print(f"{circuit:<22} {level:>5} {orig:>8} {bqs}({reduction:+.0f}%) {fid_str:>9} {time_str:>9} {status:>10}")

    # Final verdict
    print(f"\n{'='*70}")
    print(f"  VERDICT")
    print(f"{'='*70}")

    total_tests = len([r for r in results if r['success']])

    print(f"\nTests completed: {total_tests}")
    print(f"Valid optimizations: {valid_count}/{total_tests}")
    print(f"Timeouts: {timeout_count}/{total_tests}")

    if valid_count > 0:
        print(f"\n✓ BQSKit levels 3/4 achieved {valid_count} valid optimization(s)")
        print(f"  (reduction > 0% AND fidelity > 0.99)")
        print(f"\n  CONCLUSION: Higher optimization levels MAY be viable for peaked circuits")
        print(f"  at the cost of long runtime ({TIMEOUT_SECONDS/60:.0f}+ min per circuit)")
    else:
        print(f"\n✗ BQSKit levels 3/4 failed on all tested circuits")
        print(f"  (gate inflation OR low fidelity OR timeout)")
        print(f"\n  CONCLUSION: BQSKit is NOT SUITABLE for peaked circuits")
        print(f"  at ANY tested optimization level (1-4).")

        if timeout_count > 0:
            print(f"\n  Additional note: {timeout_count} run(s) exceeded {TIMEOUT_SECONDS/60:.0f} min timeout,")
            print(f"  indicating impractical runtime for research workflow.")

    # Comparison with established baselines
    print(f"\n{'='*70}")
    print(f"  COMPARISON WITH BASELINES")
    print(f"{'='*70}")
    print("\nEstablished results:")
    print("  Qiskit opt=3: P6 -11%, P9 0%, P10 0% (all valid)")
    print("  Qiskit approx=0.999: P6 -18%, P9 0%, P10 0% (all valid)")
    print("  BQSKit level 1: P6 +127%, P9 +43%, P10 +45% (all invalid, F~0.002-0.006)")
    print("  BQSKit level 2: P6 +52%, P9 +8%, P10 +9% (all invalid, F~0.0006-0.002)")
    print("\nLevels 3/4 results:")
    for result in results:
        if result['success']:
            circuit = result['circuit']
            level = result['opt_level']
            reduction = result['reduction']
            fid = result['fidelity']
            fid_str = f"F={fid:.4f}" if fid else "F=ERROR"
            status = "VALID" if reduction > 0 and fid and fid > 0.99 else "INVALID"
            print(f"  BQSKit level {level} ({circuit}): {reduction:+.1f}% ({status}, {fid_str})")


if __name__ == "__main__":
    main()
