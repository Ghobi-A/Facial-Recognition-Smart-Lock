# EdgeAuth v1.0.0

**Release status:** methodology, software and documentation are complete and audited. **A
clean Raspberry Pi benchmark is pending.** The edge figures in these notes come from an x86 cloud
vCPU and are labelled as such. A Pi 3 pilot is included, but the board was under-volted and
throttled. The project is feature-complete once
`reports/results/benchmark_pi5.json` is added (see [pi/README.md](pi/README.md)).

## What EdgeAuth is

An applied ML study of face verification for a £50 smart lock. It compares the 2022 lock's
dlib pipeline with SFace FP32/INT8 on LFW, CFP (frontal and profile) and CelebA: 5,781 people
and 22,396 pairs. It uses identity-disjoint cross-calibration, fixed-FAR thresholds set on
dense stranger sets, and person-level bootstrap intervals. It also ships a local 1:1
verification lab and a Raspberry Pi benchmark and demo. It is **not** a production
access-control system.

## Headline results (LFW, FAR fixed at 0.1%)

* **Owner lock-out (FRR):**
  * 2022 pipeline 8.7%, SFace FP32 1.5%;
  * at FAR 0.01%: 29.9% against 2.9%.
* **Same-ethnicity false accepts (estimated labels):** the 2022 pipeline accepts strangers
  estimated as Asian at 6.0%, against 0.04% for White strangers: 139× (95% CI 101–186).
  SFace's worst ratio is 3.9× (Black/White).
* **SFace sex gap:** female/male FAR 2.2× and FRR 2.5× on LFW, replicated on CelebA (FRR
  1.91×, FAR 1.76×).
* **Pose and quantisation:** profile faces defeat both pipelines. INT8 is 74% smaller, but
  not faster on x86.

## What's included

* `edgeauth-study`, a reproducible pipeline with these stages:
  * `prepare`: checksummed and pinned datasets, leakage assertions;
  * `embed` → `analyse`: dense stranger sets, fixed-FAR / cost / EER policies, subgroups,
    pigeonhole bootstrap, paired ratio intervals, FRR decomposition, common-population
    results, effective sample sizes, threshold sensitivity;
  * `benchmark`: repeated fresh-process latency, memory, sustained-load throughput,
    temperature, power and throttling, with each measurement's source recorded;
  * `figures` → `report`: generated tables;
  * optional MLflow tracking.
* Loaders for RFW and BFW, which need access requests.
* A research-style [report](reports/findings.md), [model card](MODEL_CARD.md),
  [data licences](DATA_LICENSES.md), [portfolio summary](reports/portfolio_summary.md) and
  [audit](reports/audit/AUDIT.md).
* A claim checker, run in CI, that ties headline numbers in the docs to the results.
* The verification lab: encrypted templates, quality gates, a PAD screen, and the Pi door demo.
* The 2022 implementation, preserved unchanged in [legacy/2022](legacy/2022/).

## Known limitations

* SFace's training data is undocumented and may include these celebrity benchmarks.
* Ethnicity labels are classifier estimates on LFW only.
* Each pipeline uses its own detector.
* Dataset populations differ, so absolute rates aren't comparable across datasets.
* No spoofing evaluation.
* The only Pi measurements are from a throttled Pi 3 pilot.

Full details are in §6 of the report and in the audit.

## Upgrading from the 2022 project

The 2022 Tkinter application is archived, not maintained. The verification lab
(`edgeauth enrol / verify`) and `pi/door_demo.py` replace it. They verify against a claimed
identity, require three consecutive accepted frames, and always release the relay.
