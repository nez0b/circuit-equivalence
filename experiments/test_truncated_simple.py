"""Test if truncated P9 avoids Unicode error."""

from qiskit import QuantumCircuit
import sys
sys.path.insert(0, 'experiments')
from lib.mps_verification import mps_overlap_fidelity

qc_full = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
print(f"Full P9: {qc_full.num_qubits}q, {len(qc_full.data)} gates")

# Test with first 100 gates
qc_small = QuantumCircuit(qc_full.num_qubits)
for instruction in qc_full.data[:100]:
    qc_small.append(instruction.operation, instruction.qubits)

print(f"Truncated: {qc_small.num_qubits}q, {len(qc_small.data)} gates")
print("\nAttempting MPS overlap...")

try:
    fidelity = mps_overlap_fidelity(qc_small, qc_small, max_bond=1024)
    print(f"✓ SUCCESS: F={fidelity:.10f}")
    print("Verdict: Truncated circuits work - Unicode error is gate-count dependent")
except UnicodeEncodeError:
    print("✗ FAILED: Unicode error even with 100 gates")
except Exception as e:
    print(f"✗ FAILED: {type(e).__name__}: {e}")
