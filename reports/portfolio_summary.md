# EdgeAuth: portfolio and interview summary

Every number here is checked against `reports/results/` by `reports/audit/check_claims.py`.

## Project summary (150 words)

In 2022 I built a Pi smart lock that opened for any detected face. EdgeAuth asks the
question that bug hid: once a lock verifies the claimed resident, how often does it let a
stranger in, how often does it lock the owner out, and who bears them? I compared the
2022 dlib pipeline with a modern edge model, SFace (full and 8-bit), on four
benchmarks covering 5,781 people and 22,396 pairs. Thresholds are calibrated and tested on
disjoint people. False accepts are measured on millions of stranger pairs, with
person-level bootstrap intervals. At a 0.1% false accept rate, the 2022 pipeline
locked owners out 8.7% of the time against SFace's 1.5%. It accepted strangers estimated as
Asian 139 times as often as White strangers. SFace narrows that gap but treats women worse,
which replicates on a second dataset. This is a reproducible, audited study, not a
security product.

## 30-second explanation

"My old smart-lock project opened for any face, so I turned it into a study of how face
verification fails in practice. I benchmarked the original model against a modern one on four
public datasets, set the threshold the way a security product would, at a fixed false accept
rate, and measured errors by demographic group with proper uncertainty. The headline: the old
model's average error rate looked fine, but it let in strangers estimated as Asian over a
hundred times more often than White strangers. The modern model is far better, but not
perfectly fair."

## Two-minute technical explanation

* **Setup:** 1:1 verification. Three pipelines: the 2022 HOG detector with a dlib ResNet
  embedding, and YuNet with SFace at FP32 and INT8. Four datasets: LFW, CFP frontal and
  profile, and CelebA.
* **Protocol:** each dataset is split into two halves with no person in both, and checked in
  code. A threshold chosen on one half is applied to the other, so every number is
  out-of-sample. Rates are attempt-level: a face the detector misses is a rejection.
* **Rare events:** LFW's 3,000 official impostor pairs can't resolve a 0.1% FAR. So I score
  every cross-person image pair within a half, about 7 million, and set thresholds at FAR 1%,
  0.1% and 0.01%. On the held-out half they hit 1.001%, 0.101% and 0.010%.
* **Uncertainty:** pairs that share a person aren't independent, so I use Owen's pigeonhole
  bootstrap, which resamples people and weights each pair by the product of its people's
  multiplicities. For 7 million pairs I aggregate accepted pairs into a sparse person×person
  matrix. The resampled rate is then cᵀAc / cᵀNc, with N in closed form, so it costs seconds.
  Ratios between groups use the same resamples, so their intervals are paired.
* **Results:**
  * At FAR 0.1%: owner lock-out 8.7% vs 1.5%.
  * The dlib Asian/White false accept ratio is 139× (101–186). SFace's worst ratio is 3.9×.
  * SFace's sex gap (2.2× FAR, 2.5× FRR on LFW) replicates on CelebA with annotated labels.
  * Profile faces break both models. INT8 is 74% smaller but not faster on x86.
* **Audit:**
  * I split FRR into detector failures and matcher errors.
  * I re-ran on the common population of pairs every model detected.
  * I measured how threshold-calibration uncertainty widens the intervals.
  * I checked the top false accepts for dataset label errors (six aliases, under 0.5% of
    false accepts).
  * I documented that SFace's training data is undocumented and may overlap these
    celebrities.

## CV bullets

* Designed and ran a reproducible face-verification evaluation on four public benchmarks
  (5,781 people, 22,396 pairs), with identity-disjoint cross-calibration, fixed-FAR
  thresholds on dense stranger sets (up to 7.6M pairs per half) and person-level (pigeonhole)
  bootstrap intervals.
* Showed that the 2022 pipeline's 0.1% average false accept rate hid a 6.0% rate for
  same-ethnicity strangers estimated as Asian against 0.04% for White strangers (139×, 95% CI
  101–186). A modern edge model cut owner lock-outs from 8.7% to 1.5% and narrowed the
  disparity, with a residual sex gap replicated on a second dataset.
* Built the pipeline end to end:
  * checksummed dataset builders with leakage assertions;
  * a sparse-matrix bootstrap engine verified against brute force;
  * a claim checker that ties every headline number in the docs to a results file, run in CI;
  * a Raspberry Pi benchmark covering latency, memory, power and thermal throttling.

## Ten hard interview questions

1. **Why not just report accuracy or EER?**
   Both hide the asymmetry between the two errors. A door cares about FRR at a low, fixed FAR.
   Here the EER gap between models is about half a point, but at FAR 0.01% the 2022 pipeline
   rejects owners 29.9% of the time against SFace's 2.9%.

2. **How do you know there's no leakage?**
   Halves are identity-disjoint, and that's asserted every time a dataset loads. A test also
   checks that no image appears in both halves on every prepared dataset. Thresholds only ever
   see the other half. The one leakage I *can't* rule out is training contamination: SFace may
   have been trained on these celebrities.

3. **Why a pigeonhole bootstrap rather than resampling pairs?**
   Pairs share people, so outcomes are correlated. Resampling pairs treats them as
   independent and gives intervals that are too narrow. Here the person-level FRR intervals
   are 1.12–1.27× wider, more so for small groups. A test checks the weighting against
   explicitly materialised resamples.

4. **How can you claim a FAR of 0.01% from a few thousand people?**
   With caution. The dense set contains about 1,480 false-accept image pairs at that target,
   but the bootstrap's effective sample size corresponds to only about 18 independent events
   for dlib. So FAR 0.1% is the primary operating point, and 0.01% is reported as the limit of
   what LFW supports.

5. **Your ethnicity labels come from a classifier. Why trust the disparity?**
   I don't trust its exact size. I trust its existence and direction: the interval runs from
   101× to 186×, so even substantial label noise is unlikely to remove it. And dlib never saw
   LFW identities in training. But it's one dataset with estimated labels, which is why the
   RFW and BFW loaders exist.

6. **Isn't the comparison confounded by the detector?**
   Yes. Each pipeline brings its own detector, so I decompose FRR. On LFW, dlib's 8.67% is
   0.63 points detection and 8.03 points recognition, so its gap is the matcher. On CFP-FP,
   70 of its 86 points are detection. A common-acquired population gives the same ranking.

7. **The thresholds are estimates too. Are your intervals too narrow?**
   Slightly, for dlib. Re-selecting the threshold inside every resample widens dlib's FRR
   interval 1.26×, and SFace's not at all. No conclusion changes, and the report states both.

8. **Why did dlib look stricter than SFace on White strangers?**
   One global threshold sits wherever the *mixture* puts it. LFW is 80% White, so the
   threshold is effectively tuned to White pairs, and groups whose stranger scores run higher
   absorb the false accepts. The average is fine; the distribution isn't.

9. **Would you ship INT8 on the Pi?**
   Not on current evidence. INT8 is 74% smaller, but it wasn't faster on x86. It costs a little
   FRR, and about 4 points on profiles. A Pi 3 pilot had INT8 1.8% faster, but the board was
   throttled, so a clean Pi benchmark still has to decide it.

10. **What would you do next?**
    Validate the ethnicity finding on RFW or BFW. Add a detector-swap ablation. Repeat the Pi
    benchmark on a properly powered board. Re-calibrate on consented captures from the actual door camera, because
    celebrity web photos aren't a doorway.

## Key methodological decisions

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Stranger set | dense (every cross-person pair per half) | official 3,000 pairs | resolves FAR 0.1% and 0.01%; group FAR over all strangers |
| Uncertainty | person-level pigeonhole bootstrap | pair bootstrap, normal approximation | pairs share people; intervals 1.12–1.27× wider and honest |
| Operating point | fixed FAR (0.1%), plus cost 10:1 | EER | a lock is specified by how often it lets strangers in |
| Error accounting | attempt-level (missed face = reject) | matcher-only (drop failures) | that's what a resident experiences; decomposition reported too |
| Labels | estimated (LFW) + annotated (CelebA) | wait for RFW/BFW | replicate where possible; qualify where not |
| Comparison unit | whole pipelines + common population | embedder-only ablation | matches deployment; confound measured, not hidden |

## From the 2022 system to v1.0

| | 2022 smart lock | EdgeAuth v1.0 |
|---|---|---|
| Decision | open if *any* face is detected (FAR 100%) | 1:1 against a claimed identity, calibrated threshold |
| Model | dlib defaults, 0.6 tolerance | dlib baseline + SFace FP32/INT8, compared |
| Evaluation | none | 4 datasets, out-of-sample, fixed-FAR, subgroups, bootstrap CIs |
| Storage | plaintext pickle | AES-GCM encrypted templates (lab) |
| Hardware | Tkinter on a Pi | Pi benchmark for latency, memory, power and thermals; live demo |
| Engineering | one script | tested package, CI, checksummed data, claim checks, MLflow |

## What I built vs what I used

| Mine | Third-party |
|---|---|
| Study design: protocol, policies, subgroup definitions | dlib, SFace and YuNet model weights (pre-trained, not fine-tuned) |
| Dataset builders, leakage checks, manifests | LFW, CFP and CelebA datasets |
| Dense stranger-set engine and sparse pigeonhole bootstrap | LFW attribute labels (Kumar et al.) |
| Analysis, audit diagnostics, figures, generated tables | OpenCV, dlib, NumPy/SciPy, matplotlib |
| Edge benchmark and Pi tooling; claim checker; report | Owen's pigeonhole bootstrap (method) |
| The 2022 lock and its modernisation | |
