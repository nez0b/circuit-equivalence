"""
Test error handling for edge cases and invalid inputs.
"""

from qiskit import QuantumCircuit
from lib.classical_shadows import (
    apply_pauli_rotations_to_mps,
    derandomized_pauli_shadow,
    estimate_fidelity_from_shadow,
    sample_bitstring_from_mps,
    QUIMB_AVAILABLE
)
from lib.mps_verification import qiskit_to_mps
import numpy as np

if not QUIMB_AVAILABLE:
    print("ERROR: quimb not installed. Cannot run edge case tests.")
    exit(1)

print("="*60)
print("Edge Case Testing")
print("="*60)

# Test 1: Invalid basis string (wrong length)
print("\n[Test 1] Invalid basis length...")
try:
    qc = QuantumCircuit(4)
    qc.h(0)
    mps = qiskit_to_mps(qc, return_circuit_mps=True)
    apply_pauli_rotations_to_mps(mps, "XYZ")  # Should error (3 chars for 4 qubits)
    print("  ✗ FAIL: Should have raised ValueError")
except ValueError as e:
    print(f"  ✓ PASS: Caught expected error: {e}")
except Exception as e:
    print(f"  ✗ FAIL: Unexpected error: {e}")

# Test 2: Invalid Pauli character
print("\n[Test 2] Invalid Pauli character...")
try:
    qc = QuantumCircuit(4)
    qc.h(0)
    mps = qiskit_to_mps(qc, return_circuit_mps=True)
    apply_pauli_rotations_to_mps(mps, "XYZA")  # Should error (A is invalid)
    print("  ✗ FAIL: Should have raised ValueError")
except ValueError as e:
    print(f"  ✓ PASS: Caught expected error: {e}")
except Exception as e:
    print(f"  ✗ FAIL: Unexpected error: {e}")

# Test 3: MatrixProductState without apply_gate
print("\n[Test 3] MatrixProductState error handling...")
try:
    qc = QuantumCircuit(4)
    qc.h(0)
    mps = qiskit_to_mps(qc, return_circuit_mps=False)  # Returns MatrixProductState
    apply_pauli_rotations_to_mps(mps, "XYZZ")  # Should error (no apply_gate)
    print("  ✗ FAIL: Should have raised TypeError")
except (TypeError, AttributeError) as e:
    print(f"  ✓ PASS: Caught expected error: {e}")
except Exception as e:
    print(f"  ✗ FAIL: Unexpected error: {e}")

# Test 4: Zero snapshots
print("\n[Test 4] Zero snapshots...")
try:
    qc = QuantumCircuit(4)
    qc.h(0)
    bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=0, max_bond=64)
    if bits.shape[0] == 0:
        print(f"  ✓ PASS: Empty array returned")
    else:
        print(f"  ✗ FAIL: Expected empty array, got shape {bits.shape}")
except Exception as e:
    print(f"  ⚠ WARNING: Exception raised: {e}")

# Test 5: Very small circuit (1 qubit)
print("\n[Test 5] Single-qubit circuit...")
try:
    qc = QuantumCircuit(1)
    qc.h(0)
    bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=10, max_bond=2)
    print(f"  ✓ PASS: Sampled {bits.shape[0]} snapshots")
except Exception as e:
    print(f"  ✗ FAIL: Exception raised: {e}")

# Test 6: Fidelity with empty snapshots
print("\n[Test 6] Fidelity with empty snapshots...")
try:
    qc = QuantumCircuit(4)
    qc.h(0)
    bits = np.zeros((0, 4), dtype=int)  # Empty
    recipes = []
    fid, err = estimate_fidelity_from_shadow(qc, qc, bits, recipes, max_bond=64)
    print(f"  ⚠ WARNING: Returned fidelity={fid}, error={err} (should warn about empty)")
except Exception as e:
    print(f"  ✓ PASS: Caught expected error: {e}")

print(f"\n{'='*60}")
print("Edge case testing complete")
print(f"{'='*60}")
