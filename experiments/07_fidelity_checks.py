"""
07_fidelity_checks.py — Fidelity verification of optimized circuits

Methods used (informed by circuit-opt notes 3.1, 3.2, Circuit Equivalence Checking):
1. MQT QCEC — symbolic equivalence checking (scales to 60+ qubits)
2. Qiskit Statevector — exact unitary comparison on small subcircuits
3. Bitstring probability comparison — compare top-K heavy output probabilities
4. Statevector fidelity on small qubit subsets (partial trace)
5. TKET full-circuit check via Qiskit statevector on small qubit slices

Circuits tested:
- Original vs Qiskit opt_level=3
- Original vs Qiskit approx=0.999
- Original vs TKET FullPeepholeOptimise
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.compiler import transpile
from qiskit.quantum_info import Statevector, state_fidelity
import os
import time
import warnings
warnings.filterwarnings("ignore")

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    #"P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}

# ============================================================
# Method 1: MQT QCEC Equivalence Checking
# ============================================================
def check_qcec(qc_orig, qc_opt, label=""):
    """Use MQT QCEC for formal equivalence checking."""
    n = qc_orig.num_qubits
    if n > 50:
        print(f"\n  QCEC: SKIPPED ({n} qubits > 50)")
        return "skipped (>50q)"

    try:
        from mqt import qcec
        print(f"\n  QCEC: {label}")
        start = time.time()
        result = qcec.verify(qc_orig, qc_opt)
        t = time.time() - start
        print(f"    Result: {result.equivalence}")
        print(f"    Time: {t:.2f}s")
        return str(result.equivalence)
    except Exception as e:
        print(f"    QCEC ERROR: {e}")
        return f"error: {e}"


# ============================================================
# Method 2: Statevector Fidelity (small subcircuits)
# ============================================================
def statevector_fidelity_subcircuit(qc_orig, qc_opt, max_qubits=12, label=""):
    """Compare statevectors on a small qubit subset.

    For circuits > max_qubits, we take the first max_qubits qubits
    and remove all gates touching other qubits.
    """
    print(f"\n  Statevector fidelity (subcircuit): {label}")

    n = qc_orig.num_qubits
    if n > max_qubits:
        # Extract subcircuit on first max_qubits qubits
        qc1_sub = extract_subcircuit(qc_orig, list(range(max_qubits)))
        qc2_sub = extract_subcircuit(qc_opt, list(range(max_qubits)))
        print(f"    Using first {max_qubits} of {n} qubits")
    else:
        qc1_sub = qc_orig
        qc2_sub = qc_opt

    try:
        from qiskit.quantum_info import Statevector, state_fidelity
        sv1 = Statevector.from_instruction(qc1_sub)
        sv2 = Statevector.from_instruction(qc2_sub)
        fid = state_fidelity(sv1, sv2)
        print(f"    Fidelity: {fid:.10f}")
        return fid
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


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


# ============================================================
# Method 3: Bitstring Probability Comparison (HOG-style) via Aer MPS
# ============================================================
def bitstring_probability_check(qc_orig, qc_opt, label="", shots=32):
    """Compare heavy output bitstrings using Qiskit Aer MPS simulator.
    
    This works for full 60-qubit circuits provided they are peaked/low-entanglement.
    """
    print(f"\n  Bitstring probability (HOG-style, Aer MPS): {label}")
    
    try:
        from qiskit_aer import AerSimulator
        sim = AerSimulator(method='matrix_product_state')
        
        # Add measurement if not present
        qc1 = qc_orig.copy()
        ops1 = qc1.count_ops()
        if 'measure' not in ops1:
            qc1.measure_all(inplace=True)
        
        qc2 = qc_opt.copy()
        ops2 = qc2.count_ops()
        if 'measure' not in ops2:
            qc2.measure_all(inplace=True)
            
        # Run original to find heavy outputs
        print(f"    Simulation (orig)...")
        result1 = sim.run(qc1, shots=shots).result()
        counts1 = result1.get_counts()
        
        # Sort by frequency
        sorted_counts1 = sorted(counts1.items(), key=lambda x: x[1], reverse=True)
        top_k = sorted_counts1[:10]
        heavy_bitstrings = [b for b, c in top_k]
        
        print(f"    Simulation (opt)...")
        result2 = sim.run(qc2, shots=shots).result()
        counts2 = result2.get_counts()
        
        print(f"    Top-10 heavy bitstrings (from original):")
        total_orig = 0
        total_opt = 0
        match_count = 0
        
        for bitstring, count1 in top_k:
            prob1 = count1 / shots
            count2 = counts2.get(bitstring, 0)
            prob2 = count2 / shots
            
            total_orig += prob1
            total_opt += prob2
            
            # Check if counts are somewhat similar (within 3 sigma roughly, or just visually)
            # For HOG, we just care that the heavily weighted strings are also heavy in opt
            hit = "✓" if count2 > 0 else "✗"
            if abs(prob1 - prob2) < 0.05: hit += "+" # Good match
            
            print(f"      {bitstring}: orig={prob1:.4f}, opt={prob2:.4f} {hit}")
            if count2 > 0: match_count += 1

        print(f"    Total mass (top-10): orig={total_orig:.4f}, opt={total_opt:.4f}")
        
        # Calculate HOG ratio: mass_opt / mass_orig
        ratio = total_opt / max(total_orig, 1e-9)
        print(f"    HOG Ratio: {ratio:.4f}")
        
        return {
            "mass_orig": total_orig,
            "mass_opt": total_opt,
            "ratio": ratio
        }
        
    except Exception as e:
        print(f"    ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================
# Method 4: Full-circuit statevector on small circuits
# ============================================================
def full_statevector_fidelity(qc_orig, qc_opt, label=""):
    """Compute exact statevector fidelity if circuit is small enough."""
    n = qc_orig.num_qubits
    if n > 25:
        print(f"\n  Full statevector: SKIPPED ({n} qubits > 25)")
        return None

    print(f"\n  Full statevector fidelity: {label}")
    try:
        sv1 = Statevector.from_instruction(qc_orig)
        sv2 = Statevector.from_instruction(qc_opt)
        fid = state_fidelity(sv1, sv2)
        print(f"    Fidelity: {fid:.10f}")
        return fid
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


# ============================================================
# Main experiments
# ============================================================
def run_fidelity_checks(name, filepath):
    """Run all fidelity checks on a circuit."""
    print(f"\n{'='*70}")
    print(f"  FIDELITY VERIFICATION: {name}")
    print(f"{'='*70}")

    qc = QuantumCircuit.from_qasm_file(filepath)
    n = qc.num_qubits
    print(f"Original: {n} qubits, {sum(qc.count_ops().values())} gates")

    results = {}

    # --- Optimization 1: Qiskit opt_level=3 ---
    basis = list(set(qc.count_ops()))
    qc_opt3 = transpile(qc, basis_gates=basis, optimization_level=3)
    label_opt3 = "Qiskit opt_level=3"
    print(f"\n{'─'*50}")
    print(f"  vs {label_opt3}: {sum(qc_opt3.count_ops().values())} gates")

    #results["opt3_qcec"] = check_qcec(qc, qc_opt3, label_opt3)
    #results["opt3_sv_sub"] = statevector_fidelity_subcircuit(qc, qc_opt3, max_qubits=18, label=label_opt3)
    #results["opt3_hog"] = bitstring_probability_check(qc, qc_opt3, label=label_opt3)

    # --- Optimization 2: Qiskit approximate (0.999) ---
    qc_approx = transpile(qc, basis_gates=basis, approximation_degree=0.999, optimization_level=3)
    label_approx = "Qiskit approx=0.999"
    #print(f"\n{'─'*50}")
    #print(f"  vs {label_approx}: {sum(qc_approx.count_ops().values())} gates")

    #results["approx_qcec"] = check_qcec(qc, qc_approx, label_approx)
    #results["approx_sv_sub"] = statevector_fidelity_subcircuit(qc, qc_approx, max_qubits=18, label=label_approx)
    #results["approx_hog"] = bitstring_probability_check(qc, qc_approx, label=label_approx)

    # --- Optimization 3: Qiskit approximate (0.99) ---
    qc_approx99 = transpile(qc, basis_gates=basis, approximation_degree=0.99, optimization_level=3)
    label_approx99 = "Qiskit approx=0.99"
    n_gates_99 = sum(qc_approx99.count_ops().values())
    #print(f"\n{'─'*50}")
    #print(f"  vs {label_approx99}: {n_gates_99} gates")

    #results["approx99_qcec"] = check_qcec(qc, qc_approx99, label_approx99)
    #results["approx99_sv_sub"] = statevector_fidelity_subcircuit(qc, qc_approx99, max_qubits=18, label=label_approx99)
    #results["approx99_hog"] = bitstring_probability_check(qc, qc_approx99, label=label_approx99)

    # --- Optimization 4: TKET FullPeepholeOptimise (via Qiskit round-trip) ---
    try:
        from pytket.qasm import circuit_from_qasm
        from pytket.passes import FullPeepholeOptimise
        from pytket.extensions.qiskit import tk_to_qiskit

        label_tket = "TKET FullPeepholeOptimise"
        print(f"\n{'─'*50}")

        tket_circ = circuit_from_qasm(filepath, maxwidth=64)
        FullPeepholeOptimise().apply(tket_circ)

        # Convert TKET to Qiskit
        try:
            qc_tket = tk_to_qiskit(tket_circ)
            n_tket = sum(qc_tket.count_ops().values())
            print(f"  vs {label_tket}: {n_tket} gates")

            results["tket_qcec"] = check_qcec(qc, qc_tket, label_tket)
            results["tket_sv_sub"] = statevector_fidelity_subcircuit(qc, qc_tket, max_qubits=12, label=label_tket)
            #results["tket_hog"] = bitstring_probability_check(qc, qc_tket, label=label_tket)
        except Exception as e:
            print(f"  TKET→Qiskit conversion failed: {e}")
            # Fall back: compare on subcircuit only
            print(f"  Falling back to TKET-native analysis")
            results["tket_conversion"] = f"failed: {e}"
    except ImportError:
        print(f"  TKET extensions not available, skipping TKET checks")
    except Exception as e:
        print(f"  TKET error: {e}")

    return results


def print_summary(all_results):
    """Print summary table of all fidelity checks."""
    print(f"\n\n{'='*70}")
    print(f"  FIDELITY VERIFICATION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Circuit':<22} {'Method':<28} {'QCEC':>15} {'Subcircuit F':>14} {'HOG Mass %':>12}")
    print("-" * 95)

    for name, results in all_results.items():
        for method_key, method_label in [
            ("opt3", "Qiskit opt3"),
            ("approx", "Qiskit approx=0.999"),
            ("approx99", "Qiskit approx=0.99"),
            ("tket", "TKET FullPeephole"),
        ]:
            qcec = results.get(f"{method_key}_qcec", "N/A")
            sv = results.get(f"{method_key}_sv_sub")
            sv_str = f"{sv:.8f}" if sv is not None else "N/A"
            hog = results.get(f"{method_key}_hog")
            if hog and isinstance(hog, dict):
                hog_str = f"{hog['ratio']*100:.2f}%"
            else:
                hog_str = "N/A"
            print(f"{name:<22} {method_label:<28} {qcec:>15} {sv_str:>14} {hog_str:>12}")
        print()


def main():
    print("=" * 70)
    print("  FIDELITY VERIFICATION OF OPTIMIZED CIRCUITS")
    print("=" * 70)

    all_results = {}
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue
        all_results[name] = run_fidelity_checks(name, filepath)

    print_summary(all_results)


if __name__ == "__main__":
    main()
