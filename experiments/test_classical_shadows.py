"""Test Classical Shadows Implementation

Quick sanity checks for the classical shadows functions before full integration.
"""

import numpy as np
from qiskit import QuantumCircuit, transpile

# Import our classical shadows implementation
from lib.classical_shadows import (
    derandomized_pauli_shadow,
    estimate_pauli_observable,
    estimate_fidelity_from_shadow,
    check_quimb
)

# Import MPS verification for ground truth comparison
from lib.mps_verification import (
    qiskit_to_mps,
    mps_fidelity,
    mps_overlap_fidelity
)


def test_sampling():
    """Test 1: Verify shadow sampling works on small circuit."""
    print("="*60)
    print("TEST 1: Shadow Sampling on 4-qubit Circuit")
    print("="*60)

    # Create a simple 4-qubit circuit
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(2, 3)
    # This creates |0000⟩ + |1111⟩ (GHZ state)

    try:
        # Sample 100 snapshots
        bits, recipes = derandomized_pauli_shadow(
            qc,
            n_snapshots=100,
            max_bond=64,
            seed=42
        )

        print(f"\n✓ Sampling successful!")
        print(f"  Shape: {bits.shape}")
        print(f"  Unique bases: {len(set(recipes))}")
        print(f"  Sample bases: {recipes[:5]}")
        print(f"  Sample bits: {bits[:3]}")

        return True

    except Exception as e:
        print(f"\n✗ Sampling failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_self_fidelity():
    """Test 2: Self-fidelity should be ~1.0."""
    print("\n" + "="*60)
    print("TEST 2: Self-Fidelity (same circuit vs itself)")
    print("="*60)

    # Create a more interesting circuit
    qc = QuantumCircuit(6)
    qc.h(range(6))
    for i in range(5):
        qc.cx(i, i+1)
    qc.rz(0.5, range(6))

    try:
        # Sample shadows (small number for speed)
        print("Sampling 200 snapshots...")
        bits, recipes = derandomized_pauli_shadow(
            qc,
            n_snapshots=200,
            max_bond=128,
            seed=42
        )

        # Estimate self-fidelity
        print("\nEstimating fidelity...")
        fid, err = estimate_fidelity_from_shadow(
            qc, qc,  # Same circuit
            bits, recipes,
            use_sxes=True,
            max_bond=128
        )

        print(f"\n✓ Self-fidelity: {fid:.6f} ± {err:.6f}")

        # Should be close to 1.0
        if abs(fid - 1.0) < 0.1:
            print("  ✓ Self-fidelity is close to 1.0 (as expected)")
            return True
        else:
            print(f"  ✗ Warning: Self-fidelity {fid:.4f} far from 1.0")
            return False

    except Exception as e:
        print(f"\n✗ Self-fidelity test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_cross_validation_with_mps():
    """Test 3: Compare shadow fidelity with exact MPS overlap."""
    print("\n" + "="*60)
    print("TEST 3: Cross-Validation with MPS Overlap")
    print("="*60)

    # Create two slightly different circuits
    qc1 = QuantumCircuit(8)
    qc1.h(range(8))
    for i in range(7):
        qc1.cx(i, i+1)

    qc2 = transpile(qc1, optimization_level=1, basis_gates=['u3', 'cx'])

    try:
        # Ground truth: MPS overlap
        print("Computing exact MPS overlap (ground truth)...")
        fid_mps = mps_overlap_fidelity(qc1, qc2, max_bond=256)
        print(f"  MPS overlap: F = {fid_mps:.6f}")

        # Shadow estimate
        print("\nSampling 500 shadow snapshots...")
        bits, recipes = derandomized_pauli_shadow(
            qc2,  # Sample from optimized circuit
            n_snapshots=500,
            max_bond=256,
            seed=42
        )

        print("Estimating fidelity from shadows...")
        fid_shadow, err_shadow = estimate_fidelity_from_shadow(
            qc1, qc2,
            bits, recipes,
            use_sxes=True,
            max_bond=256
        )

        print(f"\n✓ Results:")
        print(f"  MPS overlap:  F = {fid_mps:.6f} (exact)")
        print(f"  Shadow est:   F = {fid_shadow:.6f} ± {err_shadow:.6f}")
        print(f"  Difference:   ΔF = {abs(fid_mps - fid_shadow):.6f}")

        # Check if they agree within error bars
        if abs(fid_mps - fid_shadow) < 3 * err_shadow:
            print("  ✓ Shadow estimate agrees with MPS within 3σ")
            return True
        else:
            print("  ⚠ Shadow estimate differs from MPS (may need more samples)")
            return False

    except Exception as e:
        print(f"\n✗ Cross-validation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_pauli_observable():
    """Test 4: Estimate a simple Pauli observable."""
    print("\n" + "="*60)
    print("TEST 4: Pauli Observable Estimation")
    print("="*60)

    # Create |+⟩⊗4 state
    qc = QuantumCircuit(4)
    qc.h(range(4))

    try:
        # Sample with random Pauli bases
        print("Sampling 500 snapshots...")
        bits, recipes = derandomized_pauli_shadow(
            qc,
            n_snapshots=500,
            observables=None,  # Random bases
            max_bond=64,
            seed=42
        )

        # Estimate ⟨XXXX⟩ for |++++⟩ state
        # Expected: ⟨++++|X⊗X⊗X⊗X|++++⟩ = 1.0
        print("\nEstimating ⟨XXXX⟩...")
        exp_xxxx, err_xxxx = estimate_pauli_observable(
            bits, recipes,
            pauli_string="XXXX",
            n_splits=10
        )

        print(f"\n✓ Results:")
        print(f"  ⟨XXXX⟩ = {exp_xxxx:.6f} ± {err_xxxx:.6f}")
        print(f"  Expected: 1.0")
        print(f"  Difference: {abs(exp_xxxx - 1.0):.6f}")

        if abs(exp_xxxx - 1.0) < 0.2:
            print("  ✓ Observable estimate is reasonable")
            return True
        else:
            print("  ✗ Observable estimate is far from expected value")
            return False

    except Exception as e:
        print(f"\n✗ Observable estimation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("Classical Shadows Implementation Test Suite")
    print("="*60)

    # Check quimb
    try:
        check_quimb()
        print("✓ quimb is installed and available\n")
    except ImportError as e:
        print(f"✗ quimb not available: {e}")
        print("Please install: pip install quimb")
        return

    # Run tests
    tests = [
        ("Shadow Sampling", test_sampling),
        ("Self-Fidelity", test_self_fidelity),
        ("MPS Cross-Validation", test_cross_validation_with_mps),
        ("Pauli Observable", test_pauli_observable),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            passed = test_func()
            results.append((test_name, passed))
        except Exception as e:
            print(f"\n✗ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8} {test_name}")

    total = len(results)
    passed_count = sum(1 for _, p in results if p)
    print(f"\nPassed: {passed_count}/{total}")

    if passed_count == total:
        print("\n✓ All tests passed! Classical shadows implementation is working.")
    else:
        print(f"\n⚠ {total - passed_count} test(s) failed. Review errors above.")


if __name__ == "__main__":
    main()
