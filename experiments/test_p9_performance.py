"""
Measure actual performance of classical shadows on P9 (56q, 3884 gates).
Compare against projections from test_shadows_performance.py.
"""

import time
from qiskit import QuantumCircuit
from lib.classical_shadows import derandomized_pauli_shadow

print("="*60)
print("P9 Performance Measurement")
print("="*60)

# Load P9
qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
print(f"Circuit: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates")

# Measure 2000 snapshots (faster than 5k for testing)
print("\nRunning 2000 snapshots at χ=1024...")
start = time.time()
bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=2000, max_bond=1024, seed=42)
elapsed = time.time() - start

print(f"\nResults:")
print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
print(f"  Time per snapshot: {elapsed/2000*1000:.1f}ms")
print(f"  Snapshots collected: {len(bits)}")
print(f"  Unique bases: {len(set(recipes))}")

# Project to 5k snapshots
projected_5k = elapsed * 5000 / 2000
print(f"\nProjected time for 5k snapshots: {projected_5k:.1f}s ({projected_5k/60:.1f} min)")
print(f"Target: <30 min — {'✓ PASS' if projected_5k < 1800 else '✗ FAIL'}")
