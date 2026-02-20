"""
Test if MPS overlap verification avoids the Unicode error on P9.
If this works, we can use MPS overlap instead of classical shadows for large circuits.
"""

from qiskit import QuantumCircuit, transpile
import sys
sys.path.insert(0, 'experiments')
from lib.mps_verification import mps_overlap_fidelity
import time

print("="*60)
print("Testing MPS Overlap on P9 (Unicode Bypass)")
print("="*60)

# Load P9
qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
qc_opt = transpile(qc, basis_gates=['u3', 'cz'], optimization_level=3)

print(f"Original: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates")
print(f"Optimized: {qc_opt.num_qubits}q, {sum(qc_opt.count_ops().values())} gates")

# Test MPS overlap at χ=1024
print("\nAttempting MPS overlap at χ=1024...")
start = time.time()

try:
    fidelity = mps_overlap_fidelity(qc, qc_opt, max_bond=1024)
    elapsed = time.time() - start

    print(f"\n✓ SUCCESS: MPS overlap works on P9!")
    print(f"  Fidelity: {fidelity:.10f}")
    print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"\nVerdict: Can use MPS overlap for P9/P10 verification (no downgrade needed)")

except UnicodeEncodeError as e:
    print(f"\n✗ FAILED: Same Unicode error")
    print(f"  Error: {e}")
    print(f"\nVerdict: Must proceed with cotengra downgrade (Track 2)")

except Exception as e:
    print(f"\n✗ FAILED: Different error")
    print(f"  Error: {type(e).__name__}: {e}")
    print(f"\nVerdict: Investigate error, may still need downgrade")
