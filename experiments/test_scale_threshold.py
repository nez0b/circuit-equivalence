"""
Find the circuit size threshold where Unicode error starts occurring.
"""

from qiskit import QuantumCircuit, transpile
from lib.classical_shadows import derandomized_pauli_shadow

def test_circuit_size(n_qubits, depth=5):
    """Test if a circuit of given size triggers Unicode error."""
    print(f"\nTesting {n_qubits}q circuit (depth={depth})...")

    # Create a simple circuit
    qc = QuantumCircuit(n_qubits)
    for _ in range(depth):
        for i in range(n_qubits):
            qc.h(i)
        for i in range(0, n_qubits-1, 2):
            qc.cz(i, i+1)

    qc = transpile(qc, basis_gates=['u3', 'cz'], optimization_level=0)
    gate_count = sum(qc.count_ops().values())
    print(f"  Circuit: {n_qubits}q, {gate_count} gates")

    try:
        bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=10, max_bond=1024, seed=42)
        print(f"  ✓ SUCCESS: Sampled {len(bits)} snapshots")
        return True
    except UnicodeEncodeError as e:
        print(f"  ✗ FAILED: UnicodeEncodeError")
        return False
    except Exception as e:
        print(f"  ✗ FAILED: {type(e).__name__}")
        return False

print("=" * 60)
print("Finding Circuit Size Threshold for Unicode Error")
print("=" * 60)

# Test increasing sizes
sizes = [10, 20, 30, 40, 50, 56]
for n in sizes:
    success = test_circuit_size(n, depth=3)
    if not success:
        print(f"\nThreshold found: Unicode error starts at ~{n} qubits")
        break
