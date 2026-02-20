"""Test chunked verification on P9.

This tests whether the chunked circuit strategy successfully bypasses
the Unicode encoding error for large circuits.
"""

from qiskit import QuantumCircuit, transpile
import sys
sys.path.insert(0, 'experiments')
from lib.chunked_verification import verify_chunks_statevector
import time

print("="*60)
print("Testing Chunked Verification on P9")
print("="*60)

# Load P9
qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
qc_opt = transpile(qc, basis_gates=['u3', 'cz'], optimization_level=3)

print(f"Original: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates")
print(f"Optimized: {qc_opt.num_qubits}q, {sum(qc_opt.count_ops().values())} gates")
print(f"Expected chunks: ~{sum(qc.count_ops().values()) // 100}\n")

# Run chunked verification
print("Running chunked verification (chunk_size=100)...")
start = time.time()

try:
    result = verify_chunks_statevector(qc, qc_opt, chunk_size=100)
    elapsed = time.time() - start

    print(f"\n{'='*60}")
    print(f"RESULT:")
    print(f"  Equivalent: {result['equivalent']}")
    print(f"  Chunks tested: {result['chunks_tested']}/{result['num_chunks']}")
    print(f"  Min fidelity: {result['min_fidelity']:.10f}")
    print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'='*60}")

    if result['equivalent']:
        print("\n✓ SUCCESS: Chunked verification works on P9!")
        print("  Can use this method to verify ZXPass and PyZX optimizations.")
    else:
        print("\n⚠ INCOMPLETE: Verification stopped early")
        print(f"  Only {result['chunks_tested']}/{result['num_chunks']} chunks tested")

except Exception as e:
    print(f"\n✗ FAILED: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
