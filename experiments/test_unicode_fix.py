"""
Test if forcing UTF-8 encoding at Python level fixes the Unicode issue.
"""

import sys
import io

# Force UTF-8 encoding for stdout/stderr
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Also set default encoding
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['LC_ALL'] = 'C.UTF-8'
os.environ['LANG'] = 'C.UTF-8'

from qiskit import QuantumCircuit
from lib.classical_shadows import derandomized_pauli_shadow

print("=" * 60)
print("Testing Unicode Fix on P9")
print("=" * 60)

# Load P9
qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
print(f"Circuit: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates")

# Try sampling (this should fail with UnicodeEncodeError)
print("\nAttempting to sample 100 snapshots...")
try:
    bits, recipes = derandomized_pauli_shadow(qc, n_snapshots=100, max_bond=1024, seed=42)
    print(f"✓ SUCCESS: Sampled {len(bits)} snapshots")
    print(f"  Unique bases: {len(set(recipes))}")
except UnicodeEncodeError as e:
    print(f"✗ FAILED: UnicodeEncodeError still occurs")
    print(f"  Error: {e}")
except Exception as e:
    print(f"✗ FAILED: Different error occurred")
    print(f"  Error: {type(e).__name__}: {e}")
