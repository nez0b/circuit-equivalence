"""
Test if disabling immediate contraction (contract=False) avoids Unicode error.
"""

from qiskit import QuantumCircuit
from quimb.tensor.circuit import CircuitMPS

print("=" * 60)
print("Testing No-Contract Workaround on P9")
print("=" * 60)

# Load a smaller portion of P9 first (just first 100 gates)
qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
print(f"Full circuit: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates")

# Try building MPS with contract=False
print("\nBuilding MPS with contract=False...")
try:
    mps = CircuitMPS(qc.num_qubits, max_bond=1024)

    gate_count = 0
    for instruction in qc.data[:100]:  # Only first 100 gates
        gate = instruction.operation
        qubits = [qc.find_bit(q).index for q in instruction.qubits]
        gate_name = gate.name.lower()

        if gate_name == 'cz':
            # Try with contract=False
            mps.apply_gate('CZ', qubits[0], qubits[1], contract=False)
            gate_count += 1
            if gate_count % 10 == 0:
                print(f"  Applied {gate_count} gates...")
        elif gate_name == 'u3':
            params = gate.params
            mps.apply_gate('U3', qubits[0], gate_params=params, contract=False)
            gate_count += 1

    print(f"✓ SUCCESS: Applied {gate_count} gates with contract=False")
    print(f"  MPS bond dimension: {mps.max_bond()}")

except UnicodeEncodeError as e:
    print(f"✗ FAILED: UnicodeEncodeError still occurs")
    print(f"  Error: {e}")
except Exception as e:
    print(f"✗ FAILED: Different error occurred")
    print(f"  Error: {type(e).__name__}: {e}")
