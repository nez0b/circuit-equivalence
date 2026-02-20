"""Test if lower bond dimension avoids Unicode error."""

from qiskit import QuantumCircuit, transpile
import sys
sys.path.insert(0, 'experiments')
from lib.mps_verification import mps_overlap_fidelity
import time

print("Testing MPS overlap with varying χ values")
print("="*60)

qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
qc_opt = transpile(qc, basis_gates=['u3', 'cz'], optimization_level=3)

print(f"Circuit: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates\n")

# Try progressively higher bond dimensions
for chi in [32, 64, 128, 256, 512]:
    print(f"Attempting χ={chi}...", flush=True)
    start = time.time()

    try:
        fidelity = mps_overlap_fidelity(qc, qc_opt, max_bond=chi)
        elapsed = time.time() - start
        print(f"  ✓ SUCCESS: F={fidelity:.10f}, time={elapsed:.1f}s")
    except UnicodeEncodeError as e:
        print(f"  ✗ Unicode error at χ={chi}")
        break
    except Exception as e:
        print(f"  ✗ Other error: {type(e).__name__}")
        break
