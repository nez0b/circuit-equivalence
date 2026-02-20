"""Sanity test for chunked verification: verify circuit against itself."""

from qiskit import QuantumCircuit
import sys
sys.path.insert(0, 'experiments')
from lib.chunked_verification import verify_chunks_statevector
import time

print("="*60)
print("Sanity Test: Verify P9 Against Itself")
print("="*60)

# Load P9
qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
qc_copy = qc.copy()

print(f"Original: {qc.num_qubits}q, {sum(qc.count_ops().values())} gates")
print(f"Copy: {qc_copy.num_qubits}q, {sum(qc_copy.count_ops().values())} gates")
print(f"Expected chunks: ~{sum(qc.count_ops().values()) // 100}\n")

# Run chunked verification
print("Running chunked verification (chunk_size=100)...")
start = time.time()

try:
    result = verify_chunks_statevector(qc, qc_copy, chunk_size=100)
    elapsed = time.time() - start

    print(f"\n{'='*60}")
    print(f"RESULT:")
    print(f"  Equivalent: {result['equivalent']}")
    print(f"  Chunks tested: {result['chunks_tested']}/{result['num_chunks']}")
    print(f"  Min fidelity: {result['min_fidelity']:.10f}")
    print(f"  All fidelities: {[f'{f:.6f}' for f in result['chunk_fidelities'][:5]]}{'...' if len(result['chunk_fidelities']) > 5 else ''}")
    print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'='*60}")

    if result['equivalent']:
        print("\n✓ SUCCESS: Chunked verification logic works!")
        print("  Next: Test on actual optimizations (with different gate structures)")
    else:
        print("\n✗ FAILED: Sanity check failed - chunks of identical circuit don't match")

except Exception as e:
    print(f"\n✗ FAILED: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
