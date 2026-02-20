"""
18_scalable_verification.py — Comprehensive Verification Benchmarking

Implements and benchmarks all verification methods from IMPLEMENTATION-ROADMAP Phase 1.3:
- MPS overlap (deterministic, O(nχ³), global fidelity)
- QCEC (formal equivalence, ≤50q)
- Subcircuit fidelity (statistical, local only)
- HOG test (quick triage, 90 shots)

Test cases:
1. Known-Good: Qiskit opt=3 (P9/P10: F=1.0 expected)
2. Known-Good: Qiskit approx=0.999 (P6: F>0.99 expected)
3. Known-Bad: TKET on P9/P10 (F≈0.0001)
4. Known-Bad: qiskit-zx on P9/P10 (F≈0.0001)

Success criteria:
- MPS overlap agrees with QCEC on smaller circuits
- Detects TKET failures (subcircuit F≈0.8, MPS F≈0.0001)
- Bond dimension convergence shows clear plateau

References:
- IMPLEMENTATION-ROADMAP.md Phase 1.3, Phase 3
- SYNTHESIS.md Theme 3.1
- CROSS-THEME-INSIGHTS.md Insight 4: Three-Tier Verification Strategy
"""

import numpy as np
import os
import time
import warnings
from qiskit import QuantumCircuit
from qiskit.compiler import transpile
warnings.filterwarnings("ignore")

# Import verification methods
try:
    from lib.mps_verification import (
        mps_overlap_fidelity,
        mps_fidelity_with_convergence,
        QUIMB_AVAILABLE
    )
except ImportError:
    print("Warning: Could not import MPS verification")
    print("Make sure experiments/lib/mps_verification.py is in place")
    QUIMB_AVAILABLE = False

CIRCUIT_DIR = os.path.dirname(__file__)
CIRCUITS = {
    "P9_grand_summit": os.path.join(CIRCUIT_DIR, "..", "P9_grand_summit.qasm"),
    "P10_eternal_mountain": os.path.join(CIRCUIT_DIR, "..", "P10_eternal_mountain.qasm"),
}


# ============================================================
# Benchmark Test Cases
# ============================================================

def benchmark_verification_methods(circuit_name, qc_orig, qc_opt, label, expected_fidelity="unknown"):
    """Run all verification methods and compare results.

    Args:
        circuit_name: Name of the circuit being tested
        qc_orig: Original circuit
        qc_opt: Optimized circuit
        label: Description of optimization
        expected_fidelity: Expected result ("F=1.0", "F>0.99", "F<0.01", "unknown")

    Returns:
        Dictionary with results from each method
    """
    print(f"\n{'='*80}")
    print(f"BENCHMARK: {circuit_name} - {label}")
    print(f"Expected: {expected_fidelity}")
    print(f"{'='*80}")

    results = {
        'circuit': circuit_name,
        'optimization': label,
        'expected': expected_fidelity,
        'methods': {}
    }

    # Method 1: QCEC (if small enough)
    print(f"\n{'─'*60}")
    print("Method 1: MQT QCEC (Formal Equivalence)")
    print(f"{'─'*60}")
    n = qc_orig.num_qubits
    if n <= 50:
        try:
            from mqt import qcec
            start = time.time()
            result = qcec.verify(qc_orig, qc_opt)
            elapsed = time.time() - start

            results['methods']['qcec'] = {
                'result': str(result.equivalence),
                'time': elapsed
            }
            print(f"Result: {result.equivalence}")
            print(f"Time: {elapsed:.2f}s")
        except Exception as e:
            print(f"ERROR: {e}")
            results['methods']['qcec'] = {'error': str(e)}
    else:
        print(f"SKIPPED: {n} qubits > 50")
        results['methods']['qcec'] = {'skipped': f'{n}q > 50'}

    # Method 2: Subcircuit fidelity (k=12)
    print(f"\n{'─'*60}")
    print("Method 2: Subcircuit Fidelity (k=12, local only)")
    print(f"{'─'*60}")
    try:
        from experiments.lib.mps_verification import qiskit_to_mps
        from qiskit.quantum_info import Statevector, state_fidelity

        # Extract subcircuit on first 12 qubits
        max_qubits = min(12, qc_orig.num_qubits)
        qc1_sub = extract_subcircuit(qc_orig, list(range(max_qubits)))
        qc2_sub = extract_subcircuit(qc_opt, list(range(max_qubits)))

        start = time.time()
        sv1 = Statevector.from_instruction(qc1_sub)
        sv2 = Statevector.from_instruction(qc2_sub)
        fid = state_fidelity(sv1, sv2)
        elapsed = time.time() - start

        results['methods']['subcircuit'] = {
            'fidelity': float(fid),
            'qubits': max_qubits,
            'time': elapsed
        }
        print(f"Fidelity (first {max_qubits} qubits): {fid:.10f}")
        print(f"Time: {elapsed:.2f}s")
    except Exception as e:
        print(f"ERROR: {e}")
        results['methods']['subcircuit'] = {'error': str(e)}

    # Method 3: HOG test (90 shots)
    print(f"\n{'─'*60}")
    print("Method 3: HOG Test (90 shots, quick triage)")
    print(f"{'─'*60}")
    try:
        from qiskit_aer import AerSimulator
        sim = AerSimulator(method='matrix_product_state')

        qc1 = qc_orig.copy()
        if 'measure' not in qc1.count_ops():
            qc1.measure_all()

        qc2 = qc_opt.copy()
        if 'measure' not in qc2.count_ops():
            qc2.measure_all()

        start = time.time()
        shots = 90
        result1 = sim.run(qc1, shots=shots).result()
        counts1 = result1.get_counts()

        result2 = sim.run(qc2, shots=shots).result()
        counts2 = result2.get_counts()

        # Compare top-10 heavy bitstrings
        sorted_counts1 = sorted(counts1.items(), key=lambda x: x[1], reverse=True)
        top_k = sorted_counts1[:10]

        total_orig = sum(c / shots for _, c in top_k)
        total_opt = sum(counts2.get(b, 0) / shots for b, _ in top_k)

        ratio = total_opt / max(total_orig, 1e-9)
        elapsed = time.time() - start

        results['methods']['hog'] = {
            'mass_orig': total_orig,
            'mass_opt': total_opt,
            'ratio': ratio,
            'time': elapsed
        }
        print(f"Mass (top-10): orig={total_orig:.4f}, opt={total_opt:.4f}")
        print(f"HOG Ratio: {ratio:.4f}")
        print(f"Time: {elapsed:.2f}s")
    except Exception as e:
        print(f"ERROR: {e}")
        results['methods']['hog'] = {'error': str(e)}

    # Method 4: MPS Overlap (PRIMARY)
    print(f"\n{'─'*60}")
    print("Method 4: MPS Overlap (deterministic, global)")
    print(f"{'─'*60}")
    if QUIMB_AVAILABLE:
        try:
            fid = mps_overlap_fidelity(qc_orig, qc_opt, label=label, max_bond=1024)
            results['methods']['mps_overlap'] = {'fidelity': fid}
        except Exception as e:
            print(f"ERROR: {e}")
            results['methods']['mps_overlap'] = {'error': str(e)}
    else:
        print("SKIPPED: quimb not installed")
        print("Install with: pip install quimb")
        results['methods']['mps_overlap'] = {'skipped': 'quimb not installed'}

    # Method 5: Classical Shadows (statistical, global)
    print(f"\n{'─'*60}")
    print("Method 5: Classical Shadows (derandomized Pauli)")
    print(f"{'─'*60}")
    if QUIMB_AVAILABLE:
        # Only run on circuits ≤20 qubits for now (testing phase)
        if n <= 20:
            try:
                from lib.classical_shadows import (
                    derandomized_pauli_shadow,
                    estimate_fidelity_from_shadow
                )

                start = time.time()

                # Sample shadows from optimized circuit
                # Use smaller snapshot count for testing
                n_snapshots = 500
                print(f"Sampling {n_snapshots} snapshots...")
                bits, recipes = derandomized_pauli_shadow(
                    qc_opt,
                    n_snapshots=n_snapshots,
                    max_bond=1024,
                    seed=42
                )

                # Estimate fidelity
                fid, error = estimate_fidelity_from_shadow(
                    qc_orig, qc_opt,
                    bits, recipes,
                    use_sxes=True,
                    max_bond=1024
                )

                elapsed = time.time() - start

                results['methods']['classical_shadows'] = {
                    'fidelity': float(fid),
                    'error': float(error),
                    'snapshots': n_snapshots,
                    'time': elapsed
                }

                print(f"Fidelity: {fid:.6f} ± {error:.6f}")
                print(f"Snapshots: {n_snapshots}")
                print(f"Time: {elapsed:.1f}s")

            except Exception as e:
                print(f"ERROR: {e}")
                import traceback
                traceback.print_exc()
                results['methods']['classical_shadows'] = {'error': str(e)}
        else:
            print(f"SKIPPED: {n} qubits > 20 (testing phase)")
            print("NOTE: Classical shadows implemented but limited to small circuits for testing")
            results['methods']['classical_shadows'] = {'skipped': f'{n}q > 20 (testing)'}
    else:
        print("SKIPPED: quimb not installed")
        results['methods']['classical_shadows'] = {'skipped': 'quimb not installed'}

    # Summary
    print(f"\n{'='*80}")
    print("VERIFICATION SUMMARY")
    print(f"{'='*80}")
    print(f"Circuit: {circuit_name}")
    print(f"Optimization: {label}")
    print(f"Expected: {expected_fidelity}")
    print(f"\nResults:")

    for method, data in results['methods'].items():
        if 'error' in data:
            print(f"  {method:15s}: ERROR - {data['error']}")
        elif 'skipped' in data:
            print(f"  {method:15s}: SKIPPED - {data['skipped']}")
        elif method == 'qcec':
            print(f"  {method:15s}: {data['result']} ({data['time']:.2f}s)")
        elif method == 'subcircuit':
            print(f"  {method:15s}: F={data['fidelity']:.8f} ({data['qubits']}q, {data['time']:.2f}s)")
        elif method == 'hog':
            print(f"  {method:15s}: ratio={data['ratio']:.4f} ({data['time']:.2f}s)")
        elif method == 'mps_overlap' and 'fidelity' in data:
            if data['fidelity'] is not None:
                print(f"  {method:15s}: F={data['fidelity']:.10f}")
            else:
                print(f"  {method:15s}: None (see logs)")
        elif method == 'classical_shadows' and 'fidelity' in data:
            print(f"  {method:19s}: F={data['fidelity']:.6f} ± {data['error']:.6f} ({data['time']:.1f}s)")

    return results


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
# Test Cases
# ============================================================

def test_qiskit_opt3(circuit_name, filepath):
    """Test Case 1: Qiskit opt_level=3 (should be F=1.0 for P9/P10)"""
    qc = QuantumCircuit.from_qasm_file(filepath)
    basis = list(set(qc.count_ops()))
    qc_opt = transpile(qc, basis_gates=basis, optimization_level=3)

    return benchmark_verification_methods(
        circuit_name, qc, qc_opt,
        label="Qiskit opt_level=3",
        expected_fidelity="F=1.0 (no change expected for P9/P10)"
    )


def test_qiskit_approx(circuit_name, filepath):
    """Test Case 2: Qiskit approx=0.999 (F>0.99 for P6, minimal effect on P9/P10)"""
    qc = QuantumCircuit.from_qasm_file(filepath)
    basis = list(set(qc.count_ops()))
    qc_opt = transpile(qc, basis_gates=basis, approximation_degree=0.999, optimization_level=3)

    return benchmark_verification_methods(
        circuit_name, qc, qc_opt,
        label="Qiskit approx=0.999",
        expected_fidelity="F>0.99 (minimal effect on P9/P10)"
    )


def test_mps_convergence(circuit_name, filepath):
    """Test bond dimension convergence analysis."""
    if not QUIMB_AVAILABLE:
        print("\nMPS Convergence Test SKIPPED: quimb not installed")
        return None

    print(f"\n{'='*80}")
    print(f"MPS BOND DIMENSION CONVERGENCE: {circuit_name}")
    print(f"{'='*80}")

    qc = QuantumCircuit.from_qasm_file(filepath)
    basis = list(set(qc.count_ops()))
    qc_opt = transpile(qc, basis_gates=basis, optimization_level=3)

    print(f"Original: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates")
    print(f"Optimized: {sum(qc_opt.count_ops().values())} gates")

    # Test convergence
    chi_values = [64, 128, 256, 512, 1024]

    try:
        result = mps_fidelity_with_convergence(
            qc, qc_opt,
            chi_values=chi_values,
            early_stop_threshold=1e-6
        )

        print(f"\nConvergence Results:")
        print(f"  Converged: {result['converged']}")
        print(f"  Recommended χ: {result['recommended_chi']}")
        print(f"  Final fidelity: {result['final_fidelity']:.10f}")
        print(f"  Total time: {result['total_time']:.2f}s")

        print(f"\nBond Dimension Scan:")
        print(f"{'χ':>10s} {'Fidelity':>15s} {'Time (s)':>10s}")
        print(f"{'-'*10} {'-'*15} {'-'*10}")
        for chi, fid, t in zip(result['chi_values'], result['fidelities'], result['compute_times']):
            print(f"{chi:>10d} {fid:>15.10f} {t:>10.2f}")

        return result
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================
# Main Experiments
# ============================================================

def main():
    """Run comprehensive verification benchmarking."""
    print("="*80)
    print("SCALABLE CIRCUIT VERIFICATION BENCHMARKING")
    print("="*80)
    print(f"quimb available: {QUIMB_AVAILABLE}")

    if not QUIMB_AVAILABLE:
        print("\nWARNING: quimb not installed - MPS verification will be skipped")
        print("Install with: pip install quimb")
        print("Note: May require numpy version adjustment")

    all_results = []

    # Test on P9
    circuit_name = "P9_grand_summit"
    filepath = CIRCUITS[circuit_name]

    print(f"\n\nTesting: {circuit_name}")
    print(f"File: {filepath}")

    # Test Case 1: Qiskit opt_level=3
    results_opt3 = test_qiskit_opt3(circuit_name, filepath)
    all_results.append(results_opt3)

    # Test Case 2: Qiskit approx=0.999
    # results_approx = test_qiskit_approx(circuit_name, filepath)
    # all_results.append(results_approx)

    # Convergence Analysis
    if QUIMB_AVAILABLE:
        convergence_results = test_mps_convergence(circuit_name, filepath)

    # Save results
    import json
    output_dir = os.path.join(CIRCUIT_DIR, "..", "results")
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, "18_verification_benchmarks.json")
    with open(output_file, 'w') as f:
        json.dump({
            'circuit': circuit_name,
            'tests': all_results,
            'quimb_available': QUIMB_AVAILABLE
        }, f, indent=2)

    print(f"\n\nResults saved to: {output_file}")

    # Final Summary
    print(f"\n\n{'='*80}")
    print("FINAL SUMMARY")
    print(f"{'='*80}")
    print(f"Tests run: {len(all_results)}")
    print(f"quimb available: {QUIMB_AVAILABLE}")

    if not QUIMB_AVAILABLE:
        print("\nNext steps:")
        print("1. Install quimb: pip install quimb")
        print("2. Rerun this experiment to test MPS overlap verification")
        print("3. Compare MPS overlap with QCEC/subcircuit results")


if __name__ == "__main__":
    main()
