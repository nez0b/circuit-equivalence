# Unicode Encoding Error Investigation

## Problem Statement

Classical shadows implementation and MPS overlap verification are blocked on large circuits (P9/P10, 56 qubits, 3884-5564 gates) due to a `UnicodeEncodeError`:

```
UnicodeEncodeError: 'ascii' codec can't encode characters in position X-Y: ordinal not in range(128)
Location: cotengra/contract.py → numpy/_core/einsumfunc.py:1423 (c_einsum)
```

## Root Cause

**Architectural issue in cotengra:**
- Cotengra generates einsum specification strings with Unicode subscript/superscript characters (e.g., `i₁₂₃` instead of `i123`) for complex tensor contractions
- When bond dimensions grow during MPS gate application, numpy's C-level einsum cannot encode these characters in ASCII-only terminals
- The issue exists across **all tested cotengra versions: 0.5.6, 0.6.2, 0.7.5**

**Dependency constraints:**
- quimb ≥1.8.4 requires cotengra ≥0.6.1
- quimb 1.8.1 (compatible with cotengra 0.5.6) lacks the `overlap()` method needed for MPS fidelity
- Downgrading both creates API incompatibilities

## Investigation Results

### Track 1: MPS Overlap Bypass (FAILED)
Hypothesis: MPS overlap might use a different code path than classical shadows.

**Result:** Both MPS overlap and classical shadows funnel through the same bottleneck (`cotengra.array_contract() → numpy.einsum()`), so both hit the same Unicode error.

### Track 2: Cotengra Downgrade (FAILED)
Tested versions: 0.7.5 → 0.6.2 → 0.5.6

**Result:** Unicode bug exists in all versions. Even cotengra 0.5.6 (June 2024) generates Unicode subscripts for large contractions.

### Track 3: UTF-8 Locale Settings (FAILED)
Tried: `PYTHONIOENCODING=utf-8`, `LC_ALL=en_US.UTF-8`, `LANG=en_US.UTF-8`

**Result:** Error persists. The issue is in numpy's C-level einsum, which uses ASCII encoding internally.

### Track 4: Chunked Circuit Strategy (LIMITED SUCCESS)

**Approach:** Split large circuits into chunks of ≤N gates, process independently, verify chunk-by-chunk equivalence.

**Results:**
- chunk_size=100: 1/39 chunks passed (100 gates), then Unicode error
- chunk_size=50: 5/78 chunks passed (250 gates), then Unicode error
- chunk_size=40: Tests timeout or hit error

**Threshold:** Can reliably process ~200-250 gates before Unicode error appears.

**Limitation:** P9 has 3884 gates → would need ~16-20 chunks. Current approach hits Unicode error after 5 chunks (250 gates).

**Fundamental flaw:** Each chunk is tested as an independent circuit starting from |0⟩. For true equivalence verification, chunks must be applied sequentially (chunk1 → state → chunk2 → ...), which requires building the full MPS state and triggers the Unicode bug.

## Current Status (2026-02-20)

### Environment
- **cotengra:** 0.7.5 (reverted to latest after downgrade attempts failed)
- **quimb:** 1.12.1 (latest)
- **numpy:** 2.3.5 (already constrained for quimb compatibility)
- **Python:** 3.11.14

### Verified Workarounds
✓ **Use MPS overlap for small circuits (≤200 gates)**
✓ **Use MPS overlap for optimizations that drastically reduce gate count** (e.g., P6 with approximation: 2084 → 1705 gates)
✗ **Chunked strategy does not work for full P9/P10 verification**

### Blocked Experiments
- ❌ `experiments/13_verify_zxpass.py` on P9/P10 (classical shadows needed)
- ❌ `experiments/10_verify_hybrid_results.py` on P9/P10 (shadows + QCEC cross-validation)
- ⚠️  All P9/P10 verification that requires classical shadows or MPS overlap

## Recommended Actions

### Short Term (Immediate)
1. **Document limitation in CLAUDE.md:**
   - MPS overlap works for circuits ≤200 gates or optimizations with large reductions
   - Classical shadows blocked on P9/P10
   - Use subcircuit sampling for diagnostics (not global fidelity)

2. **Update experiment status in TEST_RESULTS.md:**
   - Mark Tier 2 (MPS overlap) as PASS for P6, BLOCKED for P9/P10
   - Mark Tier 3 (classical shadows) as BLOCKED for all circuits >200 gates

3. **Focus verification on circuits that CAN be verified:**
   - P6 (60q, 2084 gates) - works with both MPS and QCEC
   - Optimized versions with <200 gates
   - Subcircuits for diagnostics

### Medium Term (Research)
1. **File detailed issue with cotengra maintainers:**
   - Include stack traces, version matrix, reproduction script
   - Request ASCII-only mode or UTF-8 encoding fix
   - Reference numpy einsum encoding limitations

2. **Investigate opt_einsum backend:**
   - Check if opt_einsum can replace numpy einsum via autoray
   - May bypass C-level ASCII encoding issue

3. **Explore JAX-based tensor network libraries:**
   - TensorNetwork (Google), quimb-jax backend
   - May handle Unicode better or use different contraction algorithms

### Long Term (Alternative Approaches)
1. **Classical shadows via GPU tensor network:**
   - cuTensorNet might handle larger contractions
   - Requires GPU access, significant code rewrite

2. **Abandon classical shadows for P9/P10:**
   - Accept that QCEC + subcircuit sampling is best we can do
   - Focus optimization research on P6 (verifiable)
   - Use P9/P10 only for performance benchmarks, not correctness

3. **Migrate to circuit partitioning:**
   - Split P9 into independent subcircuits if possible
   - Verify subcircuits independently
   - May not preserve entanglement structure

## Key Takeaways

1. **Unicode bug is architectural, not version-specific:** Affects all cotengra 0.5.6-0.7.5
2. **No quick fix exists:** Downgrades, locale settings, chunking all fail
3. **Chunked strategy is fundamentally limited:** Cannot build full MPS state without triggering bug
4. **Verification strategy must adapt:** Accept limitations, focus on verifiable circuits

## Files Created During Investigation

- `experiments/test_mps_overlap_p9.py` - Track 1 test (MPS overlap bypass)
- `experiments/test_low_chi.py` - Bond dimension variation test
- `experiments/test_truncated_simple.py` - Truncated circuit test
- `experiments/lib/chunked_verification.py` - Chunked circuit verification library (limited utility)
- `experiments/test_chunked_p9.py` - Full P9 chunked test
- `experiments/test_chunked_sanity.py` - Sanity test for chunking logic
- `experiments/UNICODE_ERROR_INVESTIGATION.md` - This document

## Dependency Rollback

To restore original working state after investigation:

```bash
# pyproject.toml changes reverted (cotengra/quimb back to latest)
uv sync

# Verify:
uv run python -c "import cotengra, quimb; print(f'cotengra: {cotengra.__version__}'); print(f'quimb: {quimb.__version__}')"
# Expected: cotengra 0.7.5, quimb 1.12.1
```

## Next Steps

1. Update `experiments/TEST_RESULTS.md` with findings
2. Update `CLAUDE.md` with verification limitations
3. Mark experiments 13 and 10 as BLOCKED for P9/P10
4. File issue with cotengra project
5. Research alternative tensor network backends (opt_einsum, JAX)
