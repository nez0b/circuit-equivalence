#!/usr/bin/env python
"""Test Classical Shadows with opt_einsum Fix

Validates that classical shadows work on large circuits (P9) after the
opt_einsum fix for Unicode encoding errors.

This is a follow-up test after test_opt_einsum_fix.py passes.

Expected Outcome:
    ✓ SUCCESS: Collected 100 snapshots without UnicodeEncodeError
    Computation time: ~2-5 minutes at χ=512

Usage:
    uv run python experiments/test_shadows_unicode_fix.py
"""

import sys
import time
from pathlib import Path


def main():
    """Test classical shadows on P9 with opt_einsum."""
    print("=" * 60)
    print("Testing Classical Shadows with opt_einsum Fix")
    print("=" * 60)
    print()

    # Configure autoray FIRST
    print("Configuring autoray...")
    from experiments.lib.autoray_config import configure_autoray
    configure_autoray(verbose=True)
    print()

    # Find P9 circuit
    p9_path = Path("P9_grand_summit.qasm")
    if not p9_path.exists():
        print(f"✗ P9 circuit not found at {p9_path}")
        print("  Please run this test from the transpiler/ directory")
        return 1

    try:
        from qiskit import QuantumCircuit, transpile
        from experiments.lib.classical_shadows import derandomized_pauli_shadow

        # Load and transpile P9
        print(f"Loading circuit: {p9_path}")
        qc = QuantumCircuit.from_qasm_file(str(p9_path))
        print(f"✓ Loaded P9: {qc.num_qubits} qubits, {qc.size()} gates")

        print("\nTranspiling...")
        qc_opt = transpile(qc, basis_gates=['u3', 'cz'], optimization_level=3)
        print(f"✓ Transpiled: {qc_opt.size()} gates")

        # Collect snapshots (small batch for quick test)
        print("\nCollecting 100 classical shadow snapshots at χ=512...")
        print("(This may take 2-5 minutes...)")

        start_time = time.time()
        try:
            bits, recipes = derandomized_pauli_shadow(
                qc_opt,
                n_snapshots=100,
                max_bond=512
            )
            elapsed = time.time() - start_time

            print(f"\n✓ SUCCESS: Collected {len(bits)} snapshots in {elapsed:.1f}s")
            print(f"  Average time per snapshot: {elapsed/len(bits):.2f}s")
            print()
            print("🎉 Classical shadows work with opt_einsum!")
            print("   - No UnicodeEncodeError")
            print("   - Can now use shadows for statistical verification on P9/P10")

            return 0

        except UnicodeEncodeError as e:
            print(f"\n✗ UnicodeEncodeError still occurs: {e}")
            print("   The opt_einsum fix did NOT work for classical shadows")
            return 1

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
