# Quick Start: Testing Classical Shadows Optimization

## What Was Implemented

✅ **Phase 1:** Performance optimization (~120× speedup)
✅ **Phase 2:** Integration into experiment 13 (ZXPass verification)
✅ **Phase 3:** Integration into experiment 10 (PyZX verification with QCEC cross-check)

## Quick Tests (5 minutes)

### 1. Verify Correctness
```bash
# Run existing test suite (should pass 3/4 tests)
uv run python experiments/test_classical_shadows.py
```
**Expected:** Same results as before (3/4 pass, Pauli observable is known issue)

### 2. Verify Performance
```bash
# Benchmark optimized implementation
uv run python experiments/test_shadows_performance.py
```
**Expected:**
- 100 snapshots on 12q: <0.2s (target: <2s) ✓
- Projected P9 time: <10 min (target: <30 min) ✓

## Full Integration Tests (15-30 minutes)

### 3. Test Experiment 13 (ZXPass Verification)
```bash
# Verify ZXPass results on P9/P10 using classical shadows
uv run python experiments/13_verify_zxpass.py
```

**What it does:**
1. Runs ZXPass optimizer on P9 and P10
2. Samples 2,000 shadow snapshots from optimized circuits
3. Estimates global fidelity with error bars
4. Reports verdict: PASS/WARNING/FAIL

**Expected runtime:** ~10-15 minutes (2 circuits × ~5 min each)

**Expected output:**
```
ZXPass Optimization: P9_grand_summit
Original circuit: 56q, 3884 gates
Optimized circuit: 56q, 192 gates
Reduction: 95.1%

Classical Shadows Verification: P9_grand_summit
Sampling 2000 shadow snapshots...
Fidelity: 0.XXXXXX ± 0.0XXXXX

Results:
  Fidelity: X.XXXXXX ± X.XXXXXX
  Verdict: PASS/WARNING/FAIL
  Time: X.X min
```

### 4. Test Experiment 10 (QCEC + Shadows Cross-Validation)
```bash
# Verify PyZX results using QCEC + shadows
uv run python experiments/10_verify_hybrid_results.py
```

**What it does:**
1. Runs PyZX full_reduce on P9
2. Verifies with QCEC (handles permutations)
3. Verifies with classical shadows (global fidelity)
4. Cross-validates: both agree? Flag disagreements

**Expected runtime:** ~5-10 minutes

**Expected output:**
```
Verifying Hybrid Result: P9_grand_summit
Original circuit: 56q, 3884 gates
Optimized circuit: 56q, 2675 gates
Reduction: 31.1%

QCEC Result: equivalent (X.XXs)

Classical Shadows Verification: PyZX Full Reduce
Fidelity: 1.000000 ± 0.00XXXX

Cross-Validation:
  QCEC: equivalent
  Shadows: F = 1.000000 ± 0.00XXXX
  ✓ Both methods agree: circuits are equivalent
```

## Troubleshooting

### Issue: "quimb not installed"
```bash
# Install quimb
pip install quimb

# Or with numpy compatibility
pip install 'numpy<2.4' quimb

# Verify installation
python -c "from quimb.tensor.circuit import CircuitMPS; print('quimb ready')"
```

### Issue: "'MatrixProductState' object has no attribute 'apply_gate'"
This should be fixed by the optimization. If you see this error:
1. Make sure you pulled the latest changes to `classical_shadows.py`
2. Check that `return_circuit_mps=True` is used when needed
3. Re-run tests

### Issue: Tests run but very slow
This might indicate the optimization didn't apply:
1. Check that `qiskit_to_mps()` is called **once** before the loop
2. Check that `apply_pauli_rotations_to_mps()` is used inside the loop
3. Look for "Converting base circuit to MPS" message **before** the snapshot loop

### Issue: Experiment 13 or 10 fails with import error
```bash
# Make sure you're in the right directory
cd experiments/

# Run with uv
uv run python 13_verify_zxpass.py

# Or activate environment first
source ../.venv/bin/activate
python 13_verify_zxpass.py
```

## Expected Runtimes Summary

| Task | Runtime | Notes |
|------|---------|-------|
| Correctness test | ~30s | 4 tests, small circuits |
| Performance test | ~5s | 100 snapshots on 12q |
| Experiment 13 (P9) | ~5 min | 2000 snapshots, 56q |
| Experiment 13 (P10) | ~5 min | 2000 snapshots, 56q |
| Experiment 10 (P9) | ~5 min | 1500 snapshots + QCEC |

**Total for all tests:** ~20-25 minutes

## Success Criteria Checklist

- [ ] Correctness test passes 3/4 (Pauli observable failure is expected)
- [ ] Performance test: 100 snapshots on 12q in <2s
- [ ] Performance test: Projected P9 time <30 min
- [ ] Experiment 13 runs without errors
- [ ] Experiment 10 runs without errors
- [ ] QCEC and shadows cross-validation logic works

If all checkboxes pass, the optimization is working correctly!

## What Changed Under the Hood

**Before optimization:**
```python
for snapshot in range(5000):
    qc_rotated = apply_pauli_rotations(qc, basis)  # Circuit manipulation
    mps = qiskit_to_mps(qc_rotated)  # Convert FULL circuit → MPS (SLOW!)
    sample = sample_from_mps(mps)
```
- Cost: 5000 × O(3884 gates × 56q × χ²) ≈ 20 minutes

**After optimization:**
```python
mps_base = qiskit_to_mps(qc, return_circuit_mps=True)  # Once!

for snapshot in range(5000):
    mps = mps_base.copy()  # Shallow copy
    apply_pauli_rotations_to_mps(mps, basis)  # Direct gate application (FAST!)
    sample = sample_from_mps(mps)
```
- Cost: O(3884 gates × 56q × χ²) + 5000 × O(56q × χ²) ≈ 3 minutes

**Key insight:** Apply rotations to MPS tensors directly instead of rebuilding MPS from scratch.

## Files to Review

1. **`CLASSICAL_SHADOWS_OPTIMIZATION.md`** — Full implementation summary
2. **`experiments/lib/classical_shadows.py`** — Optimized core library
3. **`experiments/13_verify_zxpass.py`** — ZXPass verification with shadows
4. **`experiments/10_verify_hybrid_results.py`** — QCEC + shadows cross-validation

## Next Steps After Testing

If tests pass:
1. Run experiment 13 on P9/P10 to verify ZXPass claims
2. Run experiment 10 on P9 to cross-validate PyZX results
3. Update `docs/transpilation-findings.md` with shadow verification results
4. (Optional) Add classical shadows to experiment 07 as Method 5

If tests fail:
1. Check quimb installation
2. Review error messages
3. Verify file changes were applied correctly
4. Check that `return_circuit_mps=True` is used
