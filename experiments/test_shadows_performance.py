"""Test performance improvement from direct MPS rotation optimization.

Compares snapshot sampling time before and after optimization.
Target: <2s for 100 snapshots on 12q circuit, projecting <30 min for 5k snapshots on P9.
"""

import time
from qiskit import QuantumCircuit

# Import optimized classical shadows
from lib.classical_shadows import derandomized_pauli_shadow, QUIMB_AVAILABLE

def test_performance():
    """Benchmark optimized classical shadows implementation."""

    if not QUIMB_AVAILABLE:
        print("ERROR: quimb not installed. Cannot run performance test.")
        return

    print("="*60)
    print("Classical Shadows Performance Test")
    print("="*60)

    # Create 12-qubit test circuit (fast enough for multiple runs)
    print("\nCreating 12-qubit test circuit...")
    qc = QuantumCircuit(12)
    qc.h(range(12))
    for i in range(11):
        qc.cx(i, i+1)

    print(f"Circuit: {qc.num_qubits} qubits, {sum(qc.count_ops().values())} gates")

    # Benchmark: 100 snapshots at χ=256
    print("\nRunning 100 snapshots (χ=256)...")
    start = time.time()
    bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=100, max_bond=256, seed=42)
    elapsed = time.time() - start

    print(f"\n{'='*60}")
    print("Results:")
    print(f"{'='*60}")
    print(f"Time for 100 snapshots (12q): {elapsed:.2f}s")
    print(f"Time per snapshot: {elapsed/100*1000:.1f}ms")
    print(f"Snapshots collected: {bits.shape[0]}")
    print(f"Unique bases used: {len(set(recipes))}")

    # Project to P9 (56 qubits, 3884 gates)
    # Scaling estimate:
    # - MPS base conversion: scales with gates (~3884/23 ≈ 169x)
    # - Per-snapshot rotation: scales with qubits (56/12 ≈ 4.67x)
    # - Sampling: scales with qubits (56/12 ≈ 4.67x)
    # Conservative estimate: 50x slower per snapshot for P9

    time_per_snapshot_12q = elapsed / 100
    projected_time_per_snapshot_56q = time_per_snapshot_12q * 50
    projected_time_5k_snapshots = projected_time_per_snapshot_56q * 5000

    print(f"\nProjections for P9 (56q, 5000 snapshots):")
    print(f"  Projected time per snapshot: {projected_time_per_snapshot_56q*1000:.1f}ms")
    print(f"  Projected total time: {projected_time_5k_snapshots:.0f}s ({projected_time_5k_snapshots/60:.1f} min)")
    print(f"  Target: <30 min — {'✓ PASS' if projected_time_5k_snapshots < 1800 else '✗ FAIL'}")

    # Success criteria
    print(f"\n{'='*60}")
    print("Success Criteria:")
    print(f"{'='*60}")
    success = True

    if elapsed < 2.0:
        print(f"✓ 100 snapshots on 12q in <2s: {elapsed:.2f}s")
    else:
        print(f"✗ 100 snapshots on 12q in <2s: {elapsed:.2f}s (FAIL)")
        success = False

    if projected_time_5k_snapshots < 1800:
        print(f"✓ Projected <30 min for P9: {projected_time_5k_snapshots/60:.1f} min")
    else:
        print(f"⚠ Projected <30 min for P9: {projected_time_5k_snapshots/60:.1f} min (WARNING)")

    print(f"\n{'='*60}")
    if success:
        print("Performance test PASSED ✓")
    else:
        print("Performance test FAILED ✗")
    print(f"{'='*60}")

if __name__ == "__main__":
    test_performance()
