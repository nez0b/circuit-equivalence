"""
Binary search to find exact gate count where Unicode error starts.
"""

from qiskit import QuantumCircuit
from lib.classical_shadows import derandomized_pauli_shadow

def test_gates(qc_full, n_gates):
    """Test if n_gates triggers Unicode error."""
    qc = QuantumCircuit(qc_full.num_qubits)
    for instruction in qc_full.data[:n_gates]:
        qc.append(instruction.operation, instruction.qubits)

    try:
        bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=5, max_bond=1024, seed=42)
        return True  # Success
    except UnicodeEncodeError:
        return False  # Failed with Unicode error
    except Exception as e:
        print(f"  Different error at {n_gates}: {type(e).__name__}")
        return None  # Different error

print("=" * 60)
print("Binary Search for Unicode Error Threshold in P9")
print("=" * 60)

# Load P9
qc_full = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
print(f"Full P9: {qc_full.num_qubits}q, {len(qc_full.data)} gates\n")

# Binary search between 100 and 500
low, high = 100, 500

while high - low > 10:
    mid = (low + high) // 2
    print(f"Testing {mid} gates... ", end='', flush=True)

    result = test_gates(qc_full, mid)

    if result is True:
        print("✓ SUCCESS")
        low = mid
    elif result is False:
        print("✗ Unicode error")
        high = mid
    else:
        print("? Different error")
        break

print(f"\nThreshold found: {low} gates (success) → {high} gates (Unicode error)")
print(f"Range: {high - low} gates")

# Test the exact boundary
print(f"\nVerifying boundary:")
for n in range(low, high + 1, 5):
    result = test_gates(qc_full, n)
    status = "✓" if result is True else ("✗" if result is False else "?")
    print(f"  {n} gates: {status}")
