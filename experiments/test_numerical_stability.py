"""
Test numerical stability for extreme parameter values.
"""

from qiskit import QuantumCircuit
from lib.classical_shadows import derandomized_pauli_shadow, estimate_fidelity_from_shadow
import numpy as np

print("="*60)
print("Numerical Stability Testing")
print("="*60)

# Test 1: Very peaked circuit (single bitstring dominates)
print("\n[Test 1] Peaked circuit (|00...0⟩ state)...")
try:
    qc = QuantumCircuit(8)
    # |00...0⟩ state (trivial, probability 1.0 on "00000000")
    bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=100, max_bond=64, seed=42)

    # Check all sampled bitstrings are "00000000"
    bitstrings = [''.join(map(str, bits[i])) for i in range(len(bits))]
    all_zeros = all(bs == "00000000" for bs in bitstrings)

    if all_zeros:
        print(f"  ✓ PASS: All bitstrings are |00...0⟩")
    else:
        unique = set(bitstrings)
        print(f"  ⚠ WARNING: Got {len(unique)} unique bitstrings: {unique}")
except Exception as e:
    print(f"  ✗ FAIL: Exception raised: {e}")

# Test 2: Uniform superposition (all amplitudes equal)
print("\n[Test 2] Uniform superposition (|+⟩^n state)...")
try:
    qc = QuantumCircuit(6)
    qc.h(range(6))  # |++++++⟩
    bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=500, max_bond=64, seed=42)

    # Check bitstring distribution is roughly uniform
    bitstrings = [''.join(map(str, bits[i])) for i in range(len(bits))]
    unique = set(bitstrings)
    counts = {bs: bitstrings.count(bs) for bs in unique}

    print(f"  Unique bitstrings: {len(unique)} (expected: ~64 for 6q)")
    if len(unique) > 30:
        print(f"  ✓ PASS: Good diversity")
    else:
        print(f"  ⚠ WARNING: Low diversity (only {len(unique)} unique)")
except Exception as e:
    print(f"  ✗ FAIL: Exception raised: {e}")

# Test 3: Fidelity near 1.0 (identical circuits)
print("\n[Test 3] Fidelity precision near F=1.0...")
try:
    qc = QuantumCircuit(6)
    qc.h(range(6))
    qc.cx(0, 1)
    qc.cx(2, 3)

    bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=500, max_bond=128, seed=42)
    fid, err = estimate_fidelity_from_shadow(qc, qc, bits, recipes, use_sxes=True, max_bond=128)

    print(f"  Fidelity: {fid:.10f} ± {err:.10f}")
    if abs(fid - 1.0) < 0.01:
        print(f"  ✓ PASS: Fidelity close to 1.0")
    else:
        print(f"  ⚠ WARNING: Fidelity not close to 1.0 (expected ≈1.0)")
except Exception as e:
    print(f"  ✗ FAIL: Exception raised: {e}")

# Test 4: Fidelity near 0.0 (orthogonal circuits)
print("\n[Test 4] Fidelity near F=0.0 (orthogonal states)...")
try:
    qc1 = QuantumCircuit(4)
    # |0000⟩

    qc2 = QuantumCircuit(4)
    qc2.x(range(4))
    # |1111⟩ (orthogonal to |0000⟩)

    bits, recipes = derandomized_pauli_shadow(qc2, n_snapshots=200, max_bond=64, seed=42)
    fid, err = estimate_fidelity_from_shadow(qc1, qc2, bits, recipes, use_sxes=True, max_bond=64)

    print(f"  Fidelity: {fid:.10f} ± {err:.10f}")
    if fid < 0.1:
        print(f"  ✓ PASS: Fidelity close to 0.0")
    else:
        print(f"  ⚠ WARNING: Fidelity not close to 0.0 (expected ≈0.0)")
except Exception as e:
    print(f"  ✗ FAIL: Exception raised: {e}")

print(f"\n{'='*60}")
print("Numerical stability testing complete")
print(f"{'='*60}")
