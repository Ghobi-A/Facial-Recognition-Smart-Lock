# EdgeAuth v1.0 release audit

*Independent review of the implementation, statistics, engineering and documentation before
the v1.0.0 release, 28 November 2026. Severities: critical (results invalid), high (a headline
conclusion could be wrong or overstated), medium (precision or interpretation), low (polish).*

**Outcome:** no critical findings. All three high-severity findings are resolved or bounded by
analysis. Medium and low findings are fixed or documented. The one release gate still open is
the physical Raspberry Pi benchmark, and no Pi results are claimed.

## Findings

| # | Severity | Finding | Resolution | Status |
|---|---|---|---|---|
| F1 | High | **Training contamination, asymmetric between models.** SFace's training set isn't documented (the paper uses CASIA-WebFace / MS1M, celebrity datasets). dlib's author excluded LFW identities. SFace's results on these celebrity benchmarks may be inflated. | Can't be verified without non-celebrity data. Documented in the report (§6), README, model card and DATA_LICENSES. Claims are reworded to "on these benchmarks", and the dlib disparity is identified as the contamination-robust result. | Documented limitation |
| F2 | High | **Pipeline confound.** The comparison is HOG + dlib against YuNet + SFace, so detection and embedding effects were mixed. | FRR decomposed into failure to acquire and recognition. LFW: dlib's 8.67% = 0.63 FTA + 8.03 recognition, a matcher gap. CFP-FP: 70.34 of 86.46 points are detector failures. Common-acquired population results added (report §4.7). Claims reworded to "pipeline". A detector-swap ablation is out of scope. | Resolved (bounded) |
| F3 | High | **Disparity ratios quoted without uncertainty** ("140×", "67×"). | Rates now carry their person-level resamples, and ratios get paired intervals: Asian/White 139× (101–186), Black/White 66× (44–95); SFace Black/White 3.9× (2.5–5.7), female/male FAR 2.2× (1.9–2.5). One claim was weakened: the INT8 female/male FRR ratio on LFW (2.0×, 0.9–3.7) isn't significant and is now stated as such. | Resolved | <!-- claim-check: skip (quotes superseded wording) -->
| F4 | Medium | Intervals held each half's threshold fixed, ignoring calibration uncertainty. | The threshold is re-selected inside 200 resamples. FRR interval width ×1.26 for dlib, ≈1 for SFace (×0.95 / ×0.96). Reported; no conclusion changes. | Resolved |
| F5 | Medium | **Rare events at FAR 0.01%.** Dense sets resolve the rate, but people repeat. | Effective independent events at FAR 0.01%: about 18 (dlib), about 225 (SFace); false-accept concentration reported (top-10 person pairs hold 11.3% for dlib). FAR 0.1% is designated the primary operating point. | Resolved |
| F6 | Medium | Dataset populations aren't equivalent (official pairs vs dropped straddling impostors vs generated pairs). | Table notes added. Cross-dataset comparisons restricted to within-dataset effects. | Documented |
| F7 | Medium | Label provenance and LFW identity noise. | Every demographic claim is qualified as an *estimated* label, with group sizes. Manual review of the top stranger pairs found 6 identity aliases (one person filed under two names), contributing 7 of about 1,480 false accepts at FAR 0.01% (under 0.5%). Names aren't committed. | Resolved |
| F8 | Medium | Unavailable hardware sensors showed up as bare `null`s. | `measurement_sources` (`thermal_zone`, `vcgencmd`, `pmic_rails_sum`, `unavailable`) and `measured_on_target_hardware` added. Charts are labelled "development machine, not a Pi". PMIC power is documented as a rails sum, not wall power. | Resolved |
| F9 | Low | dlib's BLAS/OpenMP pools weren't pinned while OpenCV was. | `OMP/OPENBLAS/MKL_NUM_THREADS=1` set for the benchmark subprocesses and recorded in the JSON. | Resolved |
| F10 | Low | Single-run latency on a shared vCPU is noisy (dlib p95 157–400 ms across runs). | 3 fresh-process repeats; medians reported with all repeats kept in the JSON. | Resolved |
| F11 | **High (release blocker)** | **`pi/run_benchmark.sh` failed immediately:** `--state` was placed after the subcommand. The same error was in the README's reproduce block. Found by an end-to-end dry run. | Fixed in both places; the dry run now completes on x86 with sensors correctly reported as unavailable. | Resolved |
| F12 | Medium | A data-backed test failed in a fresh clone: it checked only that the cache directory existed, not the files it reads. Found by the clean-clone reproduction. | The skip condition now checks the specific files. A fresh clone gives 37 passed, 5 skipped. | Resolved |
| F13 | Low | The first claim checker was too permissive to be evidence: about 60% of random two-decimal percentages below 10% would pass. | Added a strict layer: 22 headline claims, each bound to one JSON path, recomputed at stated precision and required verbatim in the docs that quote them. The broad screen is kept as a typo check, with its false-pass rate documented. | Resolved |
| F14 | Low | README stated peak memory as "about 3 GB" without measurement. | Measured: 952 MB, about 2.5 min for the LFW analysis. Corrected. | Resolved |

### Verified correct (no change needed)

* **Identity-disjoint halves**: asserted on every dataset load. A test also checks every
  prepared dataset for image-level overlap and genuine-flag consistency.
* **Score direction**: cosine for SFace, negative Euclidean for dlib, so higher always means
  more similar. Covered by a test.
* **Threshold selection and ties**: `threshold_at_far` uses `nextafter` above the k-th score,
  so ties can't push FAR over target. Tested with 500 tied scores. Held-out FAR achieved on
  LFW for dlib: 1.001%, 0.101% and 0.010% against targets of 1%, 0.1% and 0.01%.
* **Pigeonhole bootstrap**: weights equal explicit materialised resampling to 1e-12 (50
  resamples, mixed genuine and stranger pairs). The sparse cᵀAc / cᵀNc dense estimator equals
  a weighted brute-force double loop per resample.
* **Dense enumeration**: matches a nested-loop brute force on 300 real LFW SFace embeddings
  (count of stranger pairs and FAR). No same-person pairs are included.
* **Person-level vs pair-level intervals**: FRR intervals 1.12–1.27× wider, as expected for
  dependent pairs.
* **Headline improvements are not overstated**: the dlib→SFace FRR gain at FAR 0.1% survives
  restriction to the common population (8.08% vs 1.34%). The EER gain shrinks there (0.94% vs
  0.64%), and the report says so.

## Reproducibility and engineering evidence

| Check | Result |
|---|---|
| Unit and audit tests | 42 passed locally (incl. data-backed); 37 passed + 5 skipped in a fresh clone |
| Lint / format | `ruff check` and `ruff format --check` clean on `src dashboard tests pi reports/audit` |
| CI (PR #3) | green on ubuntu 3.10, ubuntu 3.12, windows 3.12; runs the claim checker |
| Determinism | `analyse` re-run gives a **byte-identical** `lfw_verification.json` |
| Clean-clone reproduction | fresh clone of the pushed commit, fresh venv, fresh downloads and embeddings: **all four results files (LFW, CFP-FF, CFP-FP, CelebA) and `tables.md` byte-identical** to the committed versions |
| Claim audit | strict headline check plus screen: 0 unsupported numbers across README, report, model card, portfolio summary and release notes |
| Provenance | CFP SHA-256 pinned; CelebA revision and per-shard SHA-256 pinned; model weights pinned by digest; manifest SHA-256 recorded in every results file. Licences in DATA_LICENSES.md |
| Repository hygiene | `git ls-files`: no images, embeddings, parquet files, ONNX weights, pickles, databases, `mlflow.db` or `.edgeauth-study`. Results contain aggregates only (no names) |
| Legacy code | `git diff 313f4db -- legacy/` is empty: the 2022 implementation is untouched since it was archived |
| Pi script | end-to-end dry run on x86 passes; real-device run pending |

## Unresolved limitations (documented, accepted for v1.0)

1. Possible SFace training contamination (F1); unverifiable with public celebrity data.
2. Ethnicity labels are classifier estimates on a single dataset. RFW/BFW loaders exist but
   are untested against real files.
3. Pipelines are compared as wholes; no detector-swap ablation.
4. Web photos of public figures, not doorway captures; 1:1 only; no spoofing evaluation.
5. Edge numbers from a shared x86 vCPU only.

## Remaining manual actions

1. **Run the Raspberry Pi benchmark** (`bash pi/run_benchmark.sh pi5 300`, see
   [pi/README.md](../../pi/README.md)) and commit the three outputs. The report's §4.5,
   README and model card then need updating from that file.
2. **Request RFW and/or BFW** access, then run `edgeauth-study --dataset rfw --source … run`
   to replicate the ethnicity finding.
3. **Merge PR #3** once you've reviewed it.
4. **Tag `v1.0.0`** with [RELEASE_NOTES.md](../../RELEASE_NOTES.md) as the release body, after
   the Pi results land or explicitly marked "Pi benchmark pending".
