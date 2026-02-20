"""
Test P9 circuit with increasing numbers of gates to find where Unicode error occurs.
"""

from qiskit import QuantumCircuit
from lib.classical_shadows import derandomized_pauli_shadow

print("=" * 60)
print("Testing P9 with Truncated Gates")
print("=" * 60)

# Load P9
qc_full = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
total_gates = len(qc_full.data)
print(f"Full P9: {qc_full.num_qubits}q, {total_gates} gates\n")

# Test with increasing gate counts
gate_counts = [100, 500, 1000, 2000, 3000, 3884]

for n_gates in gate_counts:
    if n_gates > total_gates:
        n_gates = total_gates

    print(f"Testing with first {n_gates} gates...")

    # Create truncated circuit
    qc = QuantumCircuit(qc_full.num_qubits)
    for instruction in qc_full.data[:n_gates]:
        qc.append(instruction.operation, instruction.qubits)

    try:
        bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=10, max_bond=1024, seed=42)
        print(f"  ✓ SUCCESS: Sampled {len(bits)} snapshots\n")
    except UnicodeEncodeError as e:
        print(f"  ✗ FAILED: UnicodeEncodeError at {n_gates} gates")
        print(f"  Threshold: Unicode error appears between {gate_counts[gate_counts.index(n_gates)-1] if gate_counts.index(n_gates) > 0 else 0} and {n_gates} gates\n")
        break
    except Exception as e:
        print(f"  ✗ FAILED: {type(e).__name__}: {str(e)[:100]}\n")
        break

print("Test complete!")
