# EdgeAuth

**Who gets locked out, and who gets let in?** An applied ML study of face verification for a
£50 Raspberry Pi smart lock. It audits the lock I built in 2022 against a modern edge model,
measuring security-level error rates, demographic differentials and edge cost.

> **Research and evaluation project, not a production security system.** Nothing here is
> certified or hardened for physical access control. See [Security model](#security-model-and-validation-status).

## In 30 seconds

* **The question:** my 2022 smart lock opened for *any* detected face. Once that bug is fixed,
  how often does a face lock let a stranger in, how often does it lock the owner out, and does
  that depend on who you are?
* **What I did:** compared the 2022 pipeline (dlib) with SFace FP32 and INT8 on four public
  benchmarks: 5,781 people and 22,396 verification pairs. Every threshold is tested on people
  it was never calibrated on, false accepts are measured on up to 7.6 million stranger pairs,
  and every interval resamples *people*, not pairs.
* **What I found:**
  * At a fixed 0.1% false accept rate, the 2022 pipeline locks owners out **8.7%** of the
    time; SFace does so **1.5%** of the time.
  * The 2022 pipeline let in **6.0%** of same-ethnicity strangers estimated as Asian,
    against **0.04%** of White strangers. That's **139×** as often (95% CI 101–186).
  * SFace narrows that gap, but it still treats women worse than men, on two datasets.

| LFW, threshold fixed at FAR 0.1% | dlib (2022) | SFace FP32 | SFace INT8 |
| --- | ---: | ---: | ---: |
| Owner locked out (FRR) | 8.7% | **1.5%** | 1.7% |
| … at FAR 0.01% | 29.9% | **2.9%** | 3.9% |
| Same-ethnicity strangers let in: worst group (estimated label) | **6.0%** (Asian) | 0.46% (Black) | 0.43% (Black) |
| Same-ethnicity strangers let in: White | 0.04% | 0.12% | 0.12% |
| Profile faces rejected (CFP-FP) | 86% | 27% | 31% |
| Model size | 31.6 MB | 38.9 MB | **10.1 MB** |

**Read more:** [research report](reports/findings.md) · [all results tables](reports/tables.md) ·
[model card](MODEL_CARD.md) · [audit](reports/audit/AUDIT.md) ·
[data & licences](DATA_LICENSES.md) · [portfolio summary](reports/portfolio_summary.md)

## Research question and motivation

A door lock makes a 1:1 decision: is this the claimed resident? It can fail in two ways, with
very different costs. A *false accept* lets a stranger in; a *false reject* makes the owner try
again. Accuracy and EER hide that trade-off, and they also hide *who* bears each error. The
[2022 implementation](legacy/2022/) had a false accept rate of 100%. This project fixes it and
asks what a correct implementation actually delivers, on hardware a household would buy.

## How the evaluation works

```mermaid
flowchart LR
    A[Public datasets<br/>LFW · CFP · CelebA] --> B[prepare<br/>common manifest,<br/>identity-disjoint halves,<br/>leakage checks]
    B --> C[embed<br/>dlib 2022 · SFace FP32 · INT8<br/>cached, deterministic]
    C --> D[dense stranger sets<br/>every cross-person pair<br/>per half, up to 7.6M]
    D --> E[calibrate on one half<br/>FAR 1% / 0.1% / 0.01%,<br/>cost 10:1, EER]
    E --> F[test on the other half<br/>FRR · FAR · subgroups]
    F --> G[person-level bootstrap<br/>CIs, ratios,<br/>effective sample size]
    G --> H[reports<br/>JSON · tables · figures]
    C --> I[edge benchmark<br/>latency · memory ·<br/>power · thermals]
    I --> H
```

**Key decisions:**
* thresholds set at a **fixed FAR**, as a security product would be, not at the EER;
* **attempt-level** error rates: a face the detector misses counts as a rejection;
* **dense stranger sets**, so FAR down to 0.01% is measurable;
* a **pigeonhole bootstrap**, because pairs that share a person aren't independent.

## Findings across datasets

| FAR fixed at 0.1% | LFW EER | LFW FRR | CFP frontal FRR | CFP profile FRR | CelebA FRR |
|---|---|---|---|---|---|
| dlib (2022) | 1.37% | 8.67% | 7.74% | 86.46% | 20.70% |
| SFace FP32 | **0.80%** | **1.53%** | **2.06%** | **26.80%** | **10.43%** |
| SFace INT8 | 0.87% | 1.73% | 2.74% | 31.06% | 12.07% |

*Populations differ: LFW uses the official pairs, CFP drops impostor pairs that straddle the
halves, and CelebA's pairs are generated. Compare models within a column, not datasets across
a row.*

### 1. Security-level accuracy: the gap opens as the lock gets stricter

![FRR at fixed FAR](reports/figures/frr_at_far.png)

At FAR 1% the models are close. At FAR 0.01% the 2022 pipeline rejects the owner on 29.9% of
attempts, against SFace's 2.9%. This is matcher error, not detection: on LFW only 0.63 points
of dlib's 8.67% come from missed faces.

### 2. One global threshold isn't fair: the 2022 pipeline's ethnicity disparity

![False accepts by subgroup](reports/figures/subgroups_far_far1e-3.png)

At a 0.1% average FAR, dlib accepts same-ethnicity strangers estimated as Asian **139×**
(101–186) and Black **66×** (44–95) as often as White strangers. SFace's worst ratio is
**3.9×** (Black/White). *Caveat:* the ethnicity labels are 2009 classifier estimates on LFW
only, and the groups hold 415 and 266 people.

### 3. A residual sex gap in SFace, replicated on two datasets

SFace falsely accepts female strangers **2.2×** as often as male strangers on LFW and rejects
women **2.5×** as often. The same pattern appears on CelebA, which has annotated labels (1.9×
and 1.8×). The 2022 pipeline shows no sex gap.

### 4. Pose and quantisation trade-offs

![DET curves on CFP frontal-profile](reports/figures/cfp-fp_det_curves.png)

90° profiles defeat both pipelines, and the 2022 HOG detector misses most profile faces
entirely. INT8 SFace is **74%** smaller, costs 0.2–1 FRR points at strict FARs (about 4 on
profiles), and was not faster on x86.

## Trade-offs

| | Security (FAR) | Usability (FRR) | Compute |
|---|---|---|---|
| Stricter threshold (1% → 0.01% FAR) | 100× fewer strangers | SFace: 0.73% → 2.93% lock-outs | – |
| dlib → SFace | similar average, far fairer by group | 5.7× fewer lock-outs at 0.1% | 3.4× faster on x86 |
| FP32 → INT8 | unchanged | slightly worse, more so on hard captures | 74% smaller, not faster on x86 |

## Limitations and threats to validity

* **Training contamination (unverifiable).** SFace's training set isn't documented, and all
  four benchmarks are celebrity photos it may have seen. dlib excluded LFW identities, so its
  LFW disparity is the more robust result.
* **Estimated labels.** Ethnicity comes from a 2009 classifier on LFW only. Balanced
  benchmarks (RFW, BFW) need an access request; their loaders are ready.
* **Pipelines, not embeddings.** Each model uses its own detector. Detection failures are
  separated out in the report (§4.7), but a detector-swap ablation is out of scope.
* **No clean Raspberry Pi benchmark yet.** Edge comparisons come from a shared x86 cloud vCPU.
  A [Pi 3 pilot](reports/results/benchmark_pi3-pilot.json) took about 1.0 s per probe for both
  SFace models, but the board was under-volted and throttled, so treat that as indicative only
  ([§4.5](reports/findings.md#45-edge-cost)). It needs repeating on a proper supply ([pi/](pi/)).
* **Web photos, not a doorway; 1:1 only; no spoofing evaluation.** See [§6 of the
  report](reports/findings.md#6-limitations-and-threats-to-validity).

## Reproduce

```sh
python -m venv .venv && . .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[study,legacy,tracking]"   # legacy compiles dlib (slow)
edgeauth --state .edgeauth-study download-models
edgeauth-study run                                    # LFW: prepare, embed, analyse, benchmark, figures, tables
edgeauth-study --dataset cfp-ff run                   # likewise cfp-fp, celeba
edgeauth-study --dataset rfw --source /path/RFW/test run   # once access is granted
python reports/audit/check_claims.py                  # every headline number vs the results
```

Downloads are checksummed or pinned to a revision ([DATA_LICENSES.md](DATA_LICENSES.md)).
Seeds are fixed, so `analyse` is byte-for-byte deterministic. Caches go to `.edgeauth-study/`
(Git-ignored). The LFW analysis peaks at about 1 GB of RAM (952 MB measured) and takes about 2.5 minutes on 1 vCPU. With MLflow installed, every run
is logged (`mlflow ui`).

**Engineers:**
* code is in `src/edgeauth/study/`:
  * `datasets/`: builders and leakage checks;
  * `dense.py`: stranger-pair enumeration and the sparse bootstrap;
  * `stats.py`: rates, thresholds and the pigeonhole bootstrap;
  * `analysis.py` and `audit.py`: results and audit diagnostics;
  * `bench.py`: the edge benchmark;
* tests: `tests/test_study.py`, and `tests/test_audit.py` (independent brute-force and
  explicit-resampling checks);
* CI: Linux and Windows.

---

## The verification lab

The [2022 smart lock](legacy/2022/) rebuilt as a local 1:1 verification tool: enrolment,
encrypted templates, quality gates and a passive presentation-attack screen. It is a lab for
experimenting with consented captures, **not** an access-control product.

| Capability | Implementation |
| --- | --- |
| 1:1 verification | Three-capture enrolment, normalized template centroid and cosine comparison against one claimed identity |
| Capture screening | Single-face gate, minimum face size, framing, exposure and blur checks |
| Presentation attack detection (PAD) | Passive MobileNetV3 classifier, applied during enrolment and verification with a configurable cutoff |
| Local storage | AES-256-GCM authenticated encryption, keyed subject lookups, template replacement and deletion |
| Verification evaluation | Identity-disjoint calibration and test manifests, FAR, FRR, FMR, FNMR, ROC, DET, AUC and interpolated EER |
| Edge performance | FP32 and INT8 model sizes, single-thread CPU p50/p95 and embedding similarity |
| Results dashboard | Verification, PAD and benchmark JSON reports, with a deterministic synthetic example |

## Run locally

Use Python 3.10 or newer. The commands below work from the repository root once a virtual environment is active.

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dashboard]"
edgeauth download-models
edgeauth init
```

The first download fetches about 61 MB of model data and verifies each file against a pinned digest. After that, inference runs offline. To install one recognizer, use `edgeauth download-models --variant sface-fp32` or `--variant sface-int8`. The CPU benchmark uses both.

Use three separate JPEG or PNG captures of a consenting participant. The quality gate expects a clear, well-lit, fully visible face.

```sh
edgeauth enrol subject-a data/a-front.jpg data/a-second.jpg data/a-third.jpg
edgeauth verify subject-a data/a-probe.jpg --threshold 0.55
edgeauth delete subject-a
```

`0.55` is an example threshold for experimenting. Use the evaluation workflow to choose a threshold for your inputs. Verification returns JSON containing the decision and uses exit status 0 for acceptance, 1 for rejection and 2 for an operational error. Use `--replace` for intentional re-enrolment. After switching recognition variants, re-enrol subjects with the selected variant.

The vault never stores captures. The database and generated key default to `.edgeauth/`. Use global `--key-file` before the subcommand to keep the key outside the database directory. Keep it under the operator's OS account, back it up separately, and protect access to both locations. Removing a template affects the current vault. The operator manages copies, backups and source captures separately.

## Evaluate on consented data

Build the following CSV manifest with real paths relative to the CSV. Each identity uses one three-image reference gallery. Include genuine and impostor comparisons in both splits, and keep identity aliases, enrolment images and probe images disjoint as appropriate. Use different capture sessions for enrolment and probes.

```csv
split,reference_id,probe_id,reference_a,reference_b,reference_c,probe
calibration,cal-a,cal-a,cal/a1.jpg,cal/a2.jpg,cal/a3.jpg,cal/a4.jpg
calibration,cal-a,cal-b,cal/a1.jpg,cal/a2.jpg,cal/a3.jpg,cal/b4.jpg
test,test-a,test-a,test/a1.jpg,test/a2.jpg,test/a3.jpg,test/a4.jpg
test,test-a,test-b,test/a1.jpg,test/a2.jpg,test/a3.jpg,test/b4.jpg
```

```sh
edgeauth evaluate data/pairs.csv --target-fmr 0.01 --robustness --output reports/fp32.json --policy-out reports/fp32-policy.json
edgeauth evaluate data/pairs.csv --variant sface-int8 --target-fmr 0.01 --robustness --output reports/int8.json
edgeauth verify subject-a data/a-probe.jpg --policy reports/fp32-policy.json
edgeauth benchmark data/a-probe.jpg --output reports/latency.json
```

- Calibration selects the lowest observed threshold that meets the empirical FMR target and accepts at least one genuine calibration trial. Test scores never select the threshold. A policy binds the threshold to the exact detector, recognizer, PAD model and PAD cutoff.
- FMR and FNMR use scored trials. FAR and FRR use all attempts, with rejected captures and failed galleries counting as denials. The report shows score coverage and counts alongside the rates.
- Robustness applies reduced brightness, Gaussian blur, and 4× spatial downsampling to the held-out probe only, using the same calibration threshold throughout. These transforms measure image degradation. Pose and real capture variation require deliberately collected test data.
- Report the number of distinct participants and sessions, and treat repeated trials from the same participant as dependent. An empirical FMR of 0 with a small number of impostor trials gives limited evidence about real-world false matches. The smallest nonzero observed FMR is one divided by the number of scored impostor trials.
- Benchmarking times detection, alignment, embedding and PAD after warm-up, excluding model startup, image decoding, storage and I/O. FP32/INT8 embedding similarity for one image measures numerical drift. Verify accuracy separately on the paired manifest and re-run latency on the target device.

For PAD evaluation, use a separate CSV with columns `capture,label,species`. Use `bona-fide` and `attack` as labels and provide a grouping such as `direct`, `print` or `display`. Keep samples used for cutoff development separate from this evaluation set. The classifier error rate is APCER for attack captures and BPCER for bona fide captures. The pipeline error rate also accounts for capture-quality rejections.

```sh
edgeauth evaluate-pad data/presentations.csv --output reports/pad.json
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

The dashboard opens with synthetic example scores. Load an evaluation, PAD or latency JSON report from the sidebar. Keep source images, manifests, templates, keys and local reports out of Git.

## Security model and validation status

The lab is for a trusted local operator evaluating an untrusted capture. A still-image PAD classifier can screen some presentations. Its output cannot establish trusted sensor capture or stop arbitrary camera-stream injection. The project does not connect to a lock or expose a remote verification endpoint. Physical entry or account authentication would require a trusted capture path, a possession factor such as a passkey, retry controls, a fallback and independent PAD and accuracy testing. See [NIST SP 800-63B-4](https://pages.nist.gov/800-63-4/sp800-63b.html#biometrics) for the standard behind those deployment requirements.

Accuracy, demographic performance and latency are measured in the [LFW study](reports/findings.md). PAD coverage still needs a labelled attack dataset, and Raspberry Pi latency needs a repeat run on a properly powered board.

## Model provenance

Model files are fetched from project-owned sources and are excluded from this repository's license and history. See each source for model terms and training-data details.

- [YuNet, OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) lists MIT terms.
- [SFace, OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) lists Apache 2.0 terms.
- [Anti-Spoof MN3, Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/public/anti-spoof-mn3) lists MIT terms for the original model.
- [dlib face recognition model](https://github.com/ageitgey/face_recognition_models), used only as the 2022 baseline, is CC0.
- [LFW](https://vis-www.cs.umass.edu/lfw/) and its [attribute labels](https://www.cs.columbia.edu/CAVE/databases/pubfig/download/lfw_attributes.txt) are downloaded at run time for research use and are never committed.

```sh
python -m pip install -e ".[dev,dashboard,study]"
ruff check src dashboard tests pi
ruff format --check src dashboard tests pi
pytest -q
```
