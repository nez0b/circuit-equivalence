"""Quick test of Classical Shadows integration in experiment 18"""

from qiskit import QuantumCircuit, transpile
import sys
sys.path.insert(0, '.')

# Import from experiment 18 (just to check imports work)
from experiments.lib.classical_shadows import (
    derandomized_pauli_shadow,
    estimate_fidelity_from_shadow
)

print("✓ Classical shadows imports successful")

# Quick functional test on 8-qubit circuit
qc = QuantumCircuit(8)
qc.h(range(8))
for i in range(7):
    qc.cx(i, i+1)

qc_opt = transpile(qc, optimization_level=1, basis_gates=['u3', 'cx'])

print(f"\nCircuit: {qc.num_qubits} qubits, {qc.size()} gates")
print(f"Optimized: {qc_opt.size()} gates")

# Run minimal shadow test
print("\nSampling 100 snapshots...")
bits, recipes = derandomized_pauli_shadow(
    qc_opt,
    n_snapshots=100,
    max_bond=128,
    seed=42
)

print(f"✓ Sampling complete: {bits.shape}")

# Estimate fidelity
print("\nEstimating fidelity...")
fid, err = estimate_fidelity_from_shadow(
    qc, qc_opt,
    bits, recipes,
    use_sxes=True,
    max_bond=128
)

print(f"\n✓ Fidelity: {fid:.6f} ± {err:.6f}")
print("\n✓ Classical Shadows integration test passed!")
