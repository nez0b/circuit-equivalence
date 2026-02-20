#!/usr/bin/env python
"""Test opt_einsum Fix for Unicode Encoding Error

This script validates that using opt_einsum as the einsum backend (via autoray)
fixes the UnicodeEncodeError that occurs on large circuits (P9/P10).

Problem:
    Previous attempts to run MPS overlap on P9 (56q, 3884 gates) failed with:
    UnicodeEncodeError: 'ascii' codec can't encode characters in position X-Y

Root Cause:
    Cotengra generates einsum specs with Unicode subscript characters (i₁₂₃).
    Numpy's C-level einsum uses ASCII-only encoding.

Solution:
    Register opt_einsum.contract as the einsum implementation via autoray.
    opt_einsum has full Unicode support.

Test Phases:
    1. Check dependencies (opt_einsum, autoray, quimb installed?)
    2. Configure autoray (register opt_einsum)
    3. Verify registration (confirm opt_einsum is being used)
    4. Test on P9 (full 3884-gate circuit that previously failed)

Expected Outcome:
    ✓ SUCCESS: opt_einsum fix works!
      Fidelity: 1.0000000000
      Computation time: ~30-60s

Usage:
    uv run python experiments/test_opt_einsum_fix.py
"""

import sys
import time
from pathlib import Path

# Color codes for terminal output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
BOLD = '\033[1m'
RESET = '\033[0m'


def print_header(msg: str):
    """Print section header."""
    print(f"\n{BLUE}{BOLD}{'=' * 60}{RESET}")
    print(f"{BLUE}{BOLD}{msg}{RESET}")
    print(f"{BLUE}{BOLD}{'=' * 60}{RESET}\n")


def print_pass(msg: str):
    """Print success message."""
    print(f"{GREEN}✓ {msg}{RESET}")


def print_fail(msg: str):
    """Print failure message."""
    print(f"{RED}✗ {msg}{RESET}")


def print_warn(msg: str):
    """Print warning message."""
    print(f"{YELLOW}⚠ {msg}{RESET}")


def phase_1_check_dependencies() -> bool:
    """Phase 1: Check that all required dependencies are installed.

    Returns:
        True if all dependencies available, False otherwise
    """
    print_header("Phase 1: Check Dependencies")

    all_ok = True

    # Check opt_einsum
    try:
        import opt_einsum
        print_pass(f"opt_einsum v{opt_einsum.__version__} installed")
    except ImportError:
        print_fail("opt_einsum not installed")
        print("  Install with: uv add 'opt-einsum>=3.3.0'")
        all_ok = False

    # Check autoray
    try:
        import autoray
        print_pass(f"autoray v{autoray.__version__} installed")
    except ImportError:
        print_fail("autoray not installed")
        print("  Install with: uv add autoray")
        all_ok = False

    # Check quimb
    try:
        import quimb
        print_pass(f"quimb v{quimb.__version__} installed")
    except ImportError:
        print_fail("quimb not installed")
        print("  Install with: pip install quimb")
        all_ok = False

    # Check qiskit
    try:
        import qiskit
        print_pass(f"qiskit v{qiskit.__version__} installed")
    except ImportError:
        print_fail("qiskit not installed")
        all_ok = False

    if all_ok:
        print_pass("All dependencies installed")
    else:
        print_fail("Some dependencies missing - cannot proceed")

    return all_ok


def phase_2_configure_autoray() -> bool:
    """Phase 2: Configure autoray to use opt_einsum.

    Returns:
        True if configuration successful, False otherwise
    """
    print_header("Phase 2: Configure Autoray")

    try:
        from experiments.lib.autoray_config import configure_autoray

        success = configure_autoray(verbose=True, force=True)

        if success:
            print_pass("Autoray configured successfully")
            return True
        else:
            print_fail("Autoray configuration failed")
            return False

    except Exception as e:
        print_fail(f"Configuration error: {e}")
        import traceback
        traceback.print_exc()
        return False


def phase_3_verify_registration() -> bool:
    """Phase 3: Verify that autoray is using opt_einsum (not numpy.einsum).

    Returns:
        True if opt_einsum is registered, False otherwise
    """
    print_header("Phase 3: Verify Registration")

    try:
        from experiments.lib.autoray_config import verify_registration

        verified = verify_registration(verbose=True)

        if verified:
            print_pass("Registration verified: autoray → opt_einsum")
            return True
        else:
            print_fail("Registration failed: autoray still using numpy.einsum")
            print("  This means the fix did not work as expected")
            return False

    except Exception as e:
        print_fail(f"Verification error: {e}")
        import traceback
        traceback.print_exc()
        return False


def phase_4_test_p9_overlap() -> bool:
    """Phase 4: Test MPS overlap on P9 (the circuit that previously failed).

    This is the critical test - P9 has 3884 gates and previously failed with
    UnicodeEncodeError. If this succeeds, the fix works.

    Returns:
        True if test passes (no Unicode error, fidelity ≈ 1.0), False otherwise
    """
    print_header("Phase 4: Test P9 MPS Overlap (Critical Test)")

    # Find P9 circuit file
    p9_path = Path("P9_grand_summit.qasm")
    if not p9_path.exists():
        print_fail(f"P9 circuit not found at {p9_path}")
        print("  Please run this test from the transpiler/ directory")
        return False

    print(f"Loading circuit: {p9_path}")

    try:
        from qiskit import QuantumCircuit, transpile
        from experiments.lib.mps_verification import mps_overlap_fidelity

        # Load P9
        qc = QuantumCircuit.from_qasm_file(str(p9_path))
        print_pass(f"Loaded P9: {qc.num_qubits} qubits, {qc.size()} gates, depth {qc.depth()}")

        # Transpile with opt_level=3 (should produce identical circuit for P9)
        print("\nTranspiling with opt_level=3...")
        qc_opt = transpile(qc, basis_gates=['u3', 'cz'], optimization_level=3)
        print_pass(f"Transpiled: {qc_opt.size()} gates (expected: {qc.size()}, no change)")

        # Run MPS overlap (this is where Unicode error occurred before)
        print(f"\nComputing MPS overlap at χ=512...")
        print("(This may take 30-60 seconds...)")

        start_time = time.time()
        try:
            fidelity = mps_overlap_fidelity(qc, qc_opt, max_bond=512)
            elapsed = time.time() - start_time

            print_pass(f"MPS overlap succeeded in {elapsed:.1f}s")
            print(f"\n  Fidelity: {fidelity:.10f}")

            # Check fidelity value
            if abs(fidelity - 1.0) < 1e-6:
                print_pass("Fidelity ≈ 1.0 (circuits are equivalent)")
                print_pass("\n🎉 SUCCESS: opt_einsum fix works!")
                print("   - No UnicodeEncodeError")
                print("   - MPS overlap completed")
                print("   - Correct fidelity result")
                return True
            else:
                print_warn(f"Fidelity = {fidelity:.10f} (expected 1.0)")
                print("   MPS overlap worked, but fidelity is unexpected")
                print("   This may indicate a different issue")
                return False

        except UnicodeEncodeError as e:
            print_fail("UnicodeEncodeError still occurs!")
            print(f"  Error: {e}")
            print("\n  The opt_einsum fix did NOT resolve the issue.")
            print("  Possible reasons:")
            print("  1. autoray registration didn't work")
            print("  2. cotengra is bypassing autoray")
            print("  3. Error is from a different code path")
            return False

    except Exception as e:
        print_fail(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all test phases."""
    print_header("Testing opt_einsum Fix for Unicode Encoding Error")

    # Phase 1: Check dependencies
    if not phase_1_check_dependencies():
        print_fail("\nTest ABORTED: Missing dependencies")
        return 1

    # Phase 2: Configure autoray
    if not phase_2_configure_autoray():
        print_fail("\nTest FAILED: Could not configure autoray")
        return 1

    # Phase 3: Verify registration
    if not phase_3_verify_registration():
        print_fail("\nTest FAILED: autoray not using opt_einsum")
        return 1

    # Phase 4: Test on P9 (critical test)
    if not phase_4_test_p9_overlap():
        print_fail("\nTest FAILED: P9 MPS overlap still fails")
        return 1

    # All phases passed
    print_header("All Tests Passed ✓")
    print(f"{GREEN}{BOLD}Result: Unicode encoding error is FIXED{RESET}\n")
    print("Next steps:")
    print("1. Update documentation (remove Unicode limitation warnings)")
    print("2. Re-run blocked experiments (13_verify_zxpass.py)")
    print("3. Test classical shadows on P9 (test_shadows_unicode_fix.py)")

    return 0


if __name__ == '__main__':
    sys.exit(main())
