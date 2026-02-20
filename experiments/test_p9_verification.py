"""Test P9 Circuit MPS Overlap Verification with Progress Tracking

Tests the P9 (grand_summit) circuit to verify:
1. Progress tracking works correctly
2. Verification time matches expectations (0.5-2 min for self-overlap)
3. Fidelity computation is correct (F=1.0 for self-overlap)

Usage:
    uv run python experiments/test_p9_verification.py

Expected:
    - Gate application: ~30s with tqdm progress bar (per circuit)
    - Double circuit conversion: ~60s (two circuits for overlap)
    - Overlap computation: ~0.03s
    - Total time: ~1 minute for self-overlap (F=1.0)

Note:
    This tests self-overlap (qc vs qc), which is much faster than
    testing two different circuits. For circuit-vs-circuit verification,
    expect similar timing since both circuits have similar gate counts.

Author: BlueQubit Transpiler Project
Date: 2026-02-20
"""

import sys
import time
from pathlib import Path
from qiskit import QuantumCircuit

sys.path.insert(0, str(Path(__file__).parent))

from lib.mps_verification import (
    mps_overlap_fidelity,
    qiskit_to_mps,
    mps_fidelity,
    QUIMB_AVAILABLE
)


def main():
    if not QUIMB_AVAILABLE:
        print("✗ ERROR: quimb is not installed")
        print("  Install with: pip install quimb")
        sys.exit(1)

    print("=" * 70)
    print("P9 (Grand Summit) MPS Verification Test")
    print("=" * 70)

    # Load P9 circuit
    p9_path = Path(__file__).parent.parent / "P9_grand_summit.qasm"

    if not p9_path.exists():
        print(f"✗ ERROR: P9 circuit not found at {p9_path}")
        sys.exit(1)

    print(f"\nLoading circuit: {p9_path.name}")
    qc = QuantumCircuit.from_qasm_file(str(p9_path))

    print(f"  Qubits: {qc.num_qubits}")
    print(f"  Gates: {qc.size()}")
    print(f"  Depth: {qc.depth()}")

    # Test configuration
    max_bond = 1024
    backend = 'auto'  # Uses 'object' (fastest)

    print(f"\nConfiguration:")
    print(f"  Bond dimension (χ): {max_bond}")
    print(f"  Backend: {backend}")

    # Run verification
    print(f"\n{'='*70}")
    print("Running MPS Overlap Verification")
    print(f"{'='*70}")

    start_time = time.time()

    try:
        fidelity = mps_overlap_fidelity(
            qc, qc,  # Self-overlap (should be 1.0)
            label="P9 self-overlap",
            max_bond=max_bond,
            backend=backend
        )

        elapsed = time.time() - start_time

        print(f"\n{'='*70}")
        print("Results")
        print(f"{'='*70}")
        print(f"  Fidelity: {fidelity:.10f}")
        print(f"  Time: {elapsed:.2f}s ({elapsed/60:.1f} min)")

        # Verify correctness
        if fidelity is None:
            print(f"\n  ✗ ERROR: Verification failed (returned None)")
            sys.exit(1)
        elif abs(fidelity - 1.0) > 1e-6:
            print(f"\n  ⚠ WARNING: Self-overlap fidelity not 1.0!")
            print(f"  Expected: 1.0")
            print(f"  Got: {fidelity:.10f}")
            print(f"  Difference: {abs(fidelity - 1.0):.2e}")
            sys.exit(1)
        else:
            print(f"\n  ✅ SUCCESS: Fidelity = 1.0 (correct)")

        # Compare to expectations
        print(f"\n{'='*70}")
        print("Performance Analysis")
        print(f"{'='*70}")

        expected_min = 0.5  # Lower bound (fast case)
        expected_max = 2.0  # Upper bound (slow case)

        elapsed_min = elapsed / 60

        if elapsed_min < expected_min:
            print(f"  ⚠ FASTER than expected!")
            print(f"  Expected: {expected_min}-{expected_max} min")
            print(f"  Actual: {elapsed_min:.1f} min")
            print(f"  (This is good, but verify correctness)")
        elif elapsed_min > expected_max:
            print(f"  ⚠ SLOWER than expected!")
            print(f"  Expected: {expected_min}-{expected_max} min")
            print(f"  Actual: {elapsed_min:.1f} min")
            print(f"  (Consider optimizing or checking system load)")
        else:
            print(f"  ✅ Within expected range")
            print(f"  Expected: {expected_min}-{expected_max} min")
            print(f"  Actual: {elapsed_min:.1f} min")

        print(f"\n{'='*70}")
        print("Test Complete")
        print(f"{'='*70}")

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n{'='*70}")
        print("ERROR")
        print(f"{'='*70}")
        print(f"  Time before error: {elapsed:.2f}s")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
