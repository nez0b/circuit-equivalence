"""
Test bond dimension convergence for classical shadows on P9.
Verify that fidelity estimates stabilize at high χ.
"""

from qiskit import QuantumCircuit, transpile
from lib.classical_shadows import derandomized_pauli_shadow, estimate_fidelity_from_shadow

print("="*60)
print("Bond Dimension Convergence Test")
print("="*60)

# Create test circuit (P9 optimized with Qiskit for fast baseline)
qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
qc_opt = transpile(qc, basis_gates=['u3', 'cz'], optimization_level=3)

print(f"Circuit: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates")
print(f"Optimized: {qc_opt.num_qubits}q, {sum(qc_opt.count_ops().values())} gates")

# Test convergence at χ = 256, 512, 1024
chi_values = [256, 512, 1024]
results = []

for chi in chi_values:
    print(f"\nTesting χ={chi}...")

    # Sample 1000 snapshots (faster than 2000)
    bits, recipes = derandomized_pauli_shadow(qc_opt, n_snapshots=1000, max_bond=chi, seed=42)

    # Estimate fidelity
    fid, error = estimate_fidelity_from_shadow(qc, qc_opt, bits, recipes, use_sxes=True, max_bond=chi)

    print(f"  Fidelity: {fid:.6f} ± {error:.6f}")
    results.append((chi, fid, error))

# Check convergence
print(f"\n{'='*60}")
print("Convergence Analysis:")
print(f"{'='*60}")
for i in range(len(results)-1):
    chi1, fid1, err1 = results[i]
    chi2, fid2, err2 = results[i+1]
    delta_fid = abs(fid2 - fid1)
    print(f"χ={chi1} → χ={chi2}: ΔF = {delta_fid:.6f}")

    if delta_fid < 0.001:
        print(f"  ✓ Converged (ΔF < 0.001)")
    else:
        print(f"  ⚠ Not fully converged")

print(f"\nRecommended χ: {results[-1][0]} (highest tested)")
