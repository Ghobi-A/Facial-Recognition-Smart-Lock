# EdgeAuth: A Comparative Evaluation of Legacy and Modern Facial Recognition Models for Edge-Based Biometric Access Control

**Ghobikan Aravindan**  
Independent research · November 2026  
Working paper — follow-up to the 2022 BEng dissertation; not peer reviewed.

## Abstract

The aim of this research is to revisit the feasibility of a low-cost facial recognition access control system originally developed in 2022. The original Raspberry Pi prototype exhibited substantial limitations in reliability and computational performance. The present study compares its HOG/dlib pipeline with YuNet/SFace in full-precision and quantised configurations on LFW, CFP frontal-frontal, CFP frontal-profile and CelebA. The benchmark comprises 5,781 dataset-level identities (counting CFP once) and 22,396 verification pairs. Identity-disjoint cross-calibration, dense impostor comparisons and person-level bootstrap intervals are used to examine performance at security-relevant thresholds. At a target FAR of 0.1% on LFW, the legacy pipeline rejects 8.67% of genuine attempts (95% CI 7.46–9.86), compared with 1.53% (1.06–2.06) for SFace FP32. For same-group strangers, the legacy Asian/White false-acceptance ratio is 139× (101–186), using estimated ethnicity labels; the corresponding Black/White ratio is 66× (44–95). SFace reduces these disparities but exhibits a residual sex disparity replicated on CelebA. The INT8 configuration reduces model storage by approximately 74% but does not improve latency on the shared x86 development machine. The findings support further investigation of modern edge-based verification, rather than unrestricted deployment. Raspberry Pi performance, external ethnicity replication and presentation-attack validation remain outstanding.

**Keywords:** facial recognition, biometric verification, edge computing, Raspberry Pi, quantisation, algorithmic fairness, statistical inference.

## 1. Introduction

Technology has become an integral component of contemporary security systems, with the objects surrounding us becoming increasingly interconnected. Facial recognition is one of the technologies that has emerged as an alternative to conventional methods of identification. Its convenience, however, is dependent upon distinguishing authorised and unauthorised individuals under conditions that are not necessarily favourable to the algorithm.

In 2022, a Raspberry Pi-based security system was developed to determine whether low-cost technology was sufficiently reliable for domestic or small-scale commercial access control. The findings were not encouraging: recognition deteriorated with angle and distance, and the device exhibited thermal and timing limitations. Four years later, the question is worth revisiting. Rather than reconstructing the system using newer hardware alone, this research considers the recognition process itself. A faster model is not necessarily an improvement if its false acceptance rate is greater; similarly, a low aggregate error rate does not establish reliability across groups.

The contribution is the experimental methodology, statistical evaluation and engineering of a reproducible benchmark, rather than training a novel recognition network. The recovered implementation is retained as a historical artefact. The present research examines (i) verification performance at equivalent target false acceptance rates, (ii) demographic and capture-condition differences, and (iii) computational trade-offs between full-precision and quantised models.

## 2. Literature Review

The original dissertation considered PCA/eigenfaces, Haar cascades, HOG and support vector machines. Handcrafted descriptors represent image structure, whereas learned embeddings capture hierarchical representations from data (Dalal and Triggs, 2005; LeCun et al., 2015). The availability of pretrained networks avoids the need to train a network on a resource-constrained Raspberry Pi. Identification (1:N) must be distinguished from verification (1:1): the latter tests whether a probe matches a claimed identity.

The NIST FRVT demographic study (Grother et al., 2019) demonstrated that false-match rates can differ substantially across demographic groups, making a common operating threshold important for evaluation. RFW and BFW were developed to investigate such differences. LFW provides a widely used verification benchmark; CFP explicitly examines pose, and CelebA supplies annotated facial attributes. These datasets nevertheless differ in composition, protocols and label provenance.

A further statistical consideration is that facial comparisons sharing identities are dependent. Owen's (2007) pigeonhole bootstrap provides a basis for resampling identities rather than assuming that every pair is independent.

## 3. System Overview: Approaches to Face Detection and Recognition

### 3.1. Histogram of oriented gradients and dlib

For an image I, local gradients are approximated by central differences, g_x = I(x+1,y) − I(x−1,y) and g_y = I(x,y+1) − I(x,y−1). Gradient magnitude is sqrt(g_x² + g_y²), and orientation is atan2(g_y,g_x). Histograms are accumulated across cells and contrast-normalised across blocks. HOG locates faces; the dlib ResNet network produces the 128-dimensional representation. The baseline uses negative Euclidean distance as a similarity score.

### 3.2. YuNet and SFace

The revised pipeline uses YuNet detection, five-point alignment and SFace embeddings (Zhong et al., 2021). SFace is evaluated using full-precision and INT8 recognition weights. For unit-normalised embeddings u and v, cosine similarity is u·v and squared Euclidean distance is 2−2(u·v). Higher scores indicate greater similarity for all benchmark configurations, but model-specific thresholds are necessary.

### 3.3. Operational verification laboratory

The local application uses three enrolment captures to construct a normalised centroid for a claimed identity. Quality gates screen exposure, blur, framing, face count and size; a MobileNetV3 passive presentation-attack classifier provides an additional screen. Templates are encrypted with AES-256-GCM. The operational application and pairwise research benchmark are distinct: the latter compares two images using detector and matcher, without establishing the performance of the full enrolment or PAD pipeline.

## 4. Proposal and Methodology of Facial Recognition System

The original system used a Raspberry Pi 3 B+ with 1 GB memory, a NoIR camera, relay and solenoid. The revised system separates acquisition, alignment, representation, matching and decision. The following protocol evaluates the recognition pipelines on shared benchmark populations.

### 4.1 Data

| Dataset | People | Pairs (genuine) | What it tests | Labels |
|---|---|---|---|---|
| **LFW** View 2 | 4,281 | 6,000 (3,000) | primary benchmark, demographics, conditions | Kumar et al. (2009) attribute *classifiers*: estimated sex, ethnicity, glasses, lighting, blur |
| **CFP-FF** | 500 | 5,272 (3,500) | frontal baseline for the pose comparison | none |
| **CFP-FP** | 500 | 5,258 (3,500) | frontal vs 90° profile | profile flag |
| **CelebA** test split | 1,000 | 5,866 (2,933) | replication of sex and condition effects | annotated sex, eyeglasses, blur, age |

CelebA uses its official *test* identities, which do not appear in its training split. It has
no pair protocol, so each person contributes up to three genuine pairs, with an equal number
of impostor pairs drawn within the same half. CFP's splits are not documented as
identity-disjoint, so people are hashed to halves and impostor pairs that straddle them are
dropped. Every manifest is checked for identity leakage before analysis.

### 4.2 Models

| Model | Detector | Embedding | Score |
|---|---|---|---|
| **dlib (2022)** | HOG, 1× upsampling (library default) | dlib ResNet, 128-d | −Euclidean distance |
| **SFace FP32** | YuNet (2023) + 5-point alignment | SFace, 128-d | cosine |
| **SFace INT8** | as above | SFace, 8-bit weights | cosine |

The baseline reproduces the original HOG/dlib model configuration, not the original application’s access-control decision. When an image contains
several faces, the one nearest the centre is taken.

### 4.3 Protocol and metrics

* **Out-of-sample everything.** Each dataset is split into two identity-disjoint halves. A
  threshold chosen on one half is applied to the other, and vice versa.
* **Attempt-level rates.** If the detector misses a face (failure to acquire, FTA), that
  attempt is a rejection, not a dropped sample. *FRR* is the share of genuine attempts
  rejected; *FAR* is the share of stranger attempts accepted.
* **Dense stranger sets.** The official 3,000 impostor pairs can't measure a 0.1% FAR (that's
  three events). Instead, *every* cross-person image pair within a half is scored: 7.3-7.6
  million per half on LFW. That resolves thresholds at **FAR = 1%, 0.1% and 0.01%**, and gives
  demographic FAR over *all* same-group strangers, not a sample.
* **Threshold policies.**
  * *Fixed FAR* (the primary policy, as for a security product).
  * *Cost-based*: minimise 10·FAR + 1·FRR, treating a stranger let in as ten times worse than
    an owner retrying.
  * *EER point*.
  * For dlib, also the *2022 default* (distance 0.6).
* **Uncertainty.** 95% percentile intervals from a person-level bootstrap (1,000 resamples).
  For dense FAR, accepted pairs are aggregated to a sparse person×person matrix *A*, and the
  resampled rate is cᵀAc / cᵀNc, with N in closed form. This makes resampling 7 million pairs
  cheap.
* **Subgroups.** FRR uses genuine pairs. FAR uses stranger pairs in which *both* people belong
  to the group (sex, ethnicity) or *either* image has the condition (glasses, blur, lighting,
  turned head). Head pose is estimated from YuNet landmarks.

### 4.4. Reproducibility and computational protocol

The benchmark times JPEG decoding, detection, alignment and embedding, excluding model loading. Three fresh-process repeats are used with one CPU thread, 10 warm-up runs and 200 LFW probes per repeat; sustained load is assessed for 60 seconds. The full physical Pi protocol remains to be run; a pilot on an under-volted, throttled Raspberry Pi 3 is reported in Section 6.6. The evaluation uses pinned model and dataset digests/revisions, fixed seeds and manifest hashes. The release audit reproduced all four result JSON files and the generated tables byte-identically from a fresh clone and newly generated embeddings.

## 5. Ethical Implications

The face is a distinct and personal component of the human body. Unlike a password, the underlying biometric characteristic cannot readily be replaced following compromise. Local processing and encrypted templates mitigate some exposure, but consent, retention, key security and data minimisation remain necessary. The original study used consenting volunteers; public research datasets do not imply consent for every subsequent use. No raw facial imagery or private templates are published with this study. Demographic labels are used solely for aggregate error analysis; LFW ethnicity and sex are estimates from an attribute classifier rather than self-identification. The results do not establish biological or causal explanations for differences.

The local operator is assumed trusted and the capture untrusted. A passive classifier is not proof of liveness or capture integrity. No labelled presentation-attack evaluation or production security assessment is reported. A practical system would require independent validation, a trusted capture path, an additional possession factor, retry controls and fallback procedures.

## 6. Results and Analysis of the Proposed System

### 6.1. Historical detection and recognition results

The original dissertation reported five consenting subjects and 50 enrolment images. Table 1 reproduces the original condition-level measurements. Zero offset denotes approximately 20 cm from the camera; the timing unit was not explicitly stated in the original table.

| Offset (cm) | Angle (degrees) | Detection (%) | Recognition (%) | Mean time (unit unspecified) |
|---:|---:|---:|---:|---:|
| 0 | 0 | 100 | 100 | 8.21 |
| 0 | 45 | 93 | 93 | 11.94 |
| 0 | 60 | 86 | 86 | 13.06 |
| 20 | 0 | 100 | 100 | 10.28 |
| 20 | 45 | 86 | 86 | 13.56 |
| 20 | 60 | 80 | 80 | 15.61 |
| 40 | 0 | 100 | 100 | 15.43 |
| 40 | 45 | 86 | 86 | 17.02 |
| 40 | 60 | 66 | 66 | 17.55 |
| 60 | 0 | 93 | 93 | 16.22 |
| 60 | 45 | 80 | 80 | 18.05 |
| 60 | 60 | 66 | 66 | 19.61 |

The unweighted mean of the reported percentages is approximately 86%. However, inspection of the recovered source revealed an actuation defect: detection could trigger the relay independently of recognition. The historical percentages therefore do not establish the security of the original access-control system; no empirical historical FAR is available. The modern comparison evaluates a corrected pairwise verification protocol using the original detector and matcher, not the defective relay logic. Historical timing measurements are also not directly comparable to the modern CPU benchmark.

### 6.2 Overall accuracy

![DET curves](figures/det_curves.png)

| LFW | EER | FRR @ FAR 1% | FRR @ FAR 0.1% | FRR @ FAR 0.01% |
|---|---|---|---|---|
| dlib (2022) | 1.37% (0.96–1.75) | 1.73% (1.21–2.31) | **8.67%** (7.46–9.86) | **29.87%** (27.74–31.82) |
| SFace FP32 | **0.80%** (0.48–1.08) | **0.73%** (0.42–1.10) | **1.53%** (1.06–2.06) | **2.93%** (2.23–3.70) |
| SFace INT8 | 0.87% (0.61–1.21) | 0.87% (0.51–1.29) | 1.73% (1.19–2.31) | 3.87% (3.04–4.75) |

![FRR at fixed FAR](figures/frr_at_far.png)

The EER understates the gap. At the less restrictive 1% FAR target, the models are close.
At stricter candidate security operating points, dlib deteriorates much faster: at FAR 0.01% it rejects
the owner about **one attempt in three**, against one in thirty-four for SFace. The thresholds
calibrated on one half reproduced their target FAR on the other half almost exactly (1.001%,
0.101% and 0.010% for dlib), which demonstrates calibration agreement on these LFW halves.

### 6.3 Choosing the threshold

![Operating points](figures/operating_points.png)

The cost-based policy puts SFace at a FAR of 0.13% and an FRR of 1.37%, close to the fixed-0.1%
point. The 2022 dlib default (distance 0.6) gives a FAR of 0.53% and an FRR of 2.53%, which
sits between dlib's 1% and 0.1% fixed-FAR points. The full set of operating points is in
[`tables.md`](tables.md).

### 6.4 Demographic differentials

![FAR by subgroup at FAR 0.1%](figures/subgroups_far_far1e-3.png)

**False accepts against same-group strangers, at a global FAR of 0.1% (LFW):**

| Group | People | dlib (2022) | SFace FP32 | SFace INT8 |
|---|---|---|---|---|
| Asian | 415 | **6.02%** (4.44–7.92) | 0.13% (0.08–0.24) | 0.13% (0.08–0.22) |
| Black | 266 | **2.86%** (1.94–4.06) | 0.46% (0.29–0.68) | 0.43% (0.28–0.63) |
| Indian | 172 | 0.23% (0.10–0.41) | 0.28% (0.11–0.54) | 0.26% (0.09–0.53) |
| White | 3,418 | 0.04% (0.04–0.05) | 0.12% (0.11–0.13) | 0.12% (0.11–0.13) |
| Female | 1,054 | 0.11% (0.07–0.16) | **0.25%** (0.22–0.28) | **0.31%** (0.27–0.36) |
| Male | 3,217 | 0.15% (0.12–0.19) | 0.11% (0.11–0.13) | 0.11% (0.10–0.12) |

This is the study's main finding. With one threshold for everyone, the 2022 pipeline's false
accepts fall disproportionately on strangers estimated as Asian (**139×** the White rate, 95% CI
101–186) and Black (**66×**, 44–95). A threshold set to let in one stranger in a thousand *on
average* lets in about **one Asian stranger in seventeen**. The average hides this because LFW
is 80% White: dlib is actually *stricter* than SFace on White strangers. SFace's worst
ethnicity ratio is **3.9×** (Black/White, 2.5–5.7), and every group stays within 0.5%.

This is also the study's most robust result. dlib's training data deliberately excluded LFW
identities, which reduces the concern about LFW identity overlap for this baseline, and its intervals are far from 1. It
still rests on *estimated* ethnicity labels on a single dataset. "Asian" and "Black" here mean
"classified as such by a 2009 attribute model", and the groups contain 415 and 266 people.

The **sex differential** points the other way. dlib shows no excess for women (FAR ratio 0.7×,
0.5–1.1). SFace falsely accepts same-sex female strangers **2.2× as often** as male ones
(1.9–2.5), and **rejects women 2.5× as often** (FRR 2.79% vs 1.14%; ratio CI 1.1–4.8). The INT8
model's FRR ratio (2.0×, 0.9–3.7) is not significant on LFW alone:

![FRR by subgroup at FAR 0.1%](figures/subgroups_frr_far1e-3.png)

**Replication.** The SFace sex gap reappears on CelebA, which uses *annotated* sex labels rather
than classifier estimates: FRR 13.0% vs 6.8% (**1.91×**, 1.42–2.61) and FAR 0.19% vs 0.11%
(**1.76×**, 1.37–2.23) ([`tables.md`](tables.md#celeba)). INT8 shows the same pattern (FRR
1.72×, 1.31–2.22). dlib again shows no sex gap (FRR 1.13×, 0.95–1.35). The ethnicity finding
can't be replicated without RFW or BFW (§6).

### 6.5 Capture conditions and pose

* **Blur** roughly doubles false rejects for every model on both LFW and CelebA. SFace on
  CelebA goes from 8.8% to 23.8%, and dlib on LFW from 6.2% to 13.4% at FAR 0.1%.
* **Harsh lighting** raises FRR (SFace on LFW: 1.06% → 1.85%). Eyeglasses barely matter for
  SFace on LFW but raise its FRR by about 40% on CelebA.
* **Profile faces** are the hard limit:

| FRR @ FAR 0.1% | Frontal (CFP-FF) | Profile (CFP-FP) |
|---|---|---|
| dlib (2022) | 7.74% | **86.46%** (70.34 points of it are detector failures) |
| SFace FP32 | 2.06% | **26.80%** |
| SFace INT8 | 2.74% | 31.06% |

![DET curves, CFP-FP](figures/cfp-fp_det_curves.png)

The 2022 HOG detector misses most profile faces, so the 2022 pipeline performs at chance on
CFP-FP (EER 49.6%). Even on the 1,032 genuine pairs that every model detected (§6.8), dlib's
FRR is 54.26% against SFace's 11.43%, so its matcher fails on profiles too. That common
population is biased towards the easier profiles HOG can find, which is why SFace's rate there
is lower than its attempt-level 26.80%. A door camera should be mounted to see residents
roughly head-on.

### 6.6 Computational performance

![Accuracy vs edge cost](figures/tradeoff_x86_64-dev.png)

| x86 (1 thread) | p50 latency | p95 | Throughput | Model size | Peak RSS | Sustained drift (60 s) |
|---|---|---|---|---|---|---|
| dlib (2022) | 145 ms | 193 ms | 6.6 /s | 31.6 MB | 182 MB | +2.7% |
| SFace FP32 | **42.5 ms** | 52 ms | **22.9 /s** | 38.9 MB | 180 MB | +4.0% |
| SFace INT8 | 44.8 ms | 66 ms | 20.8 /s | **10.1 MB** | 180 MB | +1.2% |

*Per probe: JPEG decode, detect, align and embed (model load excluded). 200 LFW probes after 10
warm-up runs, each repeated 3 times in a fresh process (medians shown), then 60 s of continuous
load per model. OpenCV and the BLAS/OpenMP pools are pinned to 1 thread. Shared Intel Xeon
@ 2.1 GHz cloud vCPU, **not target hardware**: temperature, power and throttling were
unavailable and are recorded as such. dlib's p95 ranged 157–400 ms across repeats, a sign of
noisy neighbours. Sustained drift compares throughput in the last and first fifth of the run.
The benchmark script used here counted one probe too many in the first second, so the drift
shown leaves that probe out; the raw files keep the original count.*

**Raspberry Pi 3 pilot (indicative only).** The same per-probe benchmark on a Raspberry Pi 3
Model B Rev 1.2:

| Pi 3 pilot (1 thread) | p50 latency | p95 | Throughput | Peak RSS |
|---|---|---|---|---|
| SFace FP32 | 1,035 ms | 1,039 ms | 0.97 /s | 261 MB |
| SFace INT8 | 1,017 ms | 1,022 ms | 0.98 /s | 247 MB |

> **This board was under-volted and throttled.** `vcgencmd get_throttled` read `0x50005` after
> both 60 s sustained runs: under-voltage and throttling were active then, and had occurred since
> boot. The SoC peaked at 47.8 °C, so the power supply is a likelier cause than heat. The timings
> are not a fair measure of the hardware. Board power and the 2022 dlib pipeline were not
> measured. A clean run needs `0x0` before and after (see [`pi/README.md`](../pi/README.md)).
> [Raw results](results/benchmark_pi3-pilot.json) · [Sustained run](figures/thermal_pi3-pilot.png)
> (its first point is one probe too high, as explained above)

On x86, SFace is 3.4× faster than the 2022 pipeline and more accurate, though this does not establish a hardware-independent improvement. INT8 cuts model size by 74% but is about 5% *slower* on this CPU. It costs 0.2-1 points of FRR
at strict FARs, and about 4 points on profiles. INT8 was 1.8% *faster* in the Pi 3
pilot, which is too small a gap, on a throttled board, to show that ARM's integer kernels help.

### 6.7 How much does person-level resampling matter?

Person-level intervals for FRR are **1.12-1.27× wider** than pair-level ones on LFW
([`tables.md`](tables.md#person-level-vs-pair-level-intervals)). The effect is largest for
minority groups, where a few people contribute many pairs. Pair-level intervals would have
overstated the precision of exactly the comparisons that matter most.

### 6.8 Audit: detection failures, a common population, and rare-event precision

**Detection vs recognition.** Attempt-level FRR mixes detector failures (no face found) with
matcher rejections. On LFW at FAR 0.1%, dlib's 8.67% FRR breaks down as 0.63% failure to acquire
plus 8.03% recognition error, so its gap to SFace is a *matcher* gap. On CFP-FP the opposite
holds: 70.34 of dlib's 86.46 points are detector failures.

**Common population.** Restricting every model to the pairs that all three models acquired
(2,981 of LFW's 3,000 genuine pairs) leaves the conclusions intact:

| LFW, common population | FRR @ FAR 0.1% | EER |
|---|---|---|
| dlib (2022) | 8.08% (6.96–9.25) | 0.94% |
| SFace FP32 | 1.34% (0.90–1.83) | 0.64% |
| SFace INT8 | 1.54% (1.04–2.09) | 0.81% |

dlib's EER falls from 1.37% to 0.94% once its detector failures are removed. On EER alone, the
2022 *embedding* is closer to SFace than the headline suggests. The difference that matters
for a door lies at strict FARs, where the gap survives in full.

**Rare-event precision.** Dense sets resolve small FARs, but people repeat across pairs. At FAR
0.01%, dlib's 1,473 false-accept image pairs come from 854 person pairs, and the top ten
account for 11.3%. The bootstrap's effective sample size corresponds to about 18 independent
false-accept events for dlib, against about 225 for SFace. So 0.01% is the limit of what LFW can
support. FAR 0.1% (about 79 effective events for dlib) is the primary operating point for that
reason.

**Threshold uncertainty.** The intervals above hold each half's threshold fixed. Re-selecting
the FAR-0.1% threshold inside every resample widens dlib's FRR interval **1.26×**, and leaves
SFace's unchanged (0.95×). The conditional intervals are therefore slightly optimistic for
dlib, and no conclusion changes.

**Label noise.** Inspecting the highest-scoring "stranger" pairs found six LFW identity aliases
(the same person filed under two names, such as Cristina Fernández / Cristina Kirchner). They
contribute 7 of about 1,480 false accepts at FAR 0.01%, under 0.5%, so they don't affect the
results.

### 6.9. Discussion and threats to validity

* **Training contamination (unverifiable).** OpenCV's SFace model card doesn't state its
  training set. The SFace paper trains on CASIA-WebFace and MS1M, celebrity datasets likely to
  contain people from LFW, CFP and CelebA. dlib's training *excluded LFW identities* but used
  FaceScrub and VGG Face, which may overlap CFP and CelebA. SFace's advantage on these
  celebrity benchmarks may therefore be inflated, and how much can't be measured without
  non-celebrity data. Reported exclusion of LFW identities from dlib training reduces this particular concern for the legacy baseline; it does not eliminate all sources of bias.
* **Pipelines, not embeddings.** Each model is compared with its own detector (HOG vs YuNet).
  §6.8 separates the two for FRR. A detector-swapped ablation was deliberately left out of
  scope.
* **Non-equivalent populations across datasets.** LFW uses its official pairs. CFP drops
  impostor pairs that straddle the re-assigned halves, and CelebA's pairs are generated (up to
  three genuine pairs per person). Compare datasets by *within-dataset* effects (model
  ranking, direction of a gap), not absolute rates.

* **No balanced ethnicity benchmark yet.** The ethnicity result rests on LFW alone, with
  *estimated* labels from 2009-era attribute classifiers and a coarse four-way split. RFW and
  BFW loaders are written but untested until access is granted.
* **Web photos, not a doorway.** All four datasets are photos of public figures. Transfer of either relative findings or absolute rates to doorway captures has not been established.
* **Group sizes.** The Indian group has 172 people on LFW, so its intervals are wide.
* **1:1 only.** The 2022 lock did 1:N identification. Its false match rate grows roughly with
  the number of enrolled residents.
* **No spoofing.** Presentation attacks are out of scope here. The lab's PAD screen needs a
  labelled attack dataset to evaluate (`edgeauth evaluate-pad`).
* **Hardware.** Edge comparisons are from an x86 container. The only Pi data is a throttled Pi 3
  pilot (Section 6.6).

### 6.10. Research quality assurance

The [release audit](audit/AUDIT.md) records 14 findings, including training contamination, the detector/matcher confound, uncertainty around disparity ratios and a corrected Pi benchmark invocation. No critical findings were recorded by that audit. The cached-data test run reports 42 passes; a fresh clone reports 37 passes and five skips. The strict claim checker binds 22 headline figures to result JSON paths; its broader numerical screen is a typo check rather than proof of semantic correctness. The four benchmark result files and generated tables were reproduced byte-identically. These checks support repeatability, not external validity.

## 7. Conclusion

The primary purpose of this study was to revisit the design and feasibility of a Raspberry Pi facial recognition security system. The modern SFace pipelines substantially reduce genuine rejection at matched target FARs on the examined benchmarks. Nevertheless, aggregate performance obscures subgroup differences, and the legacy LFW ethnicity disparity has not yet been independently replicated on a balanced dataset. SFace's residual sex disparity appears on two benchmarks. Profile capture remains particularly challenging. Quantisation offers a significant storage advantage but no latency advantage in the expanded x86 benchmark.

The findings consequently favour SFace FP32 as a candidate for further controlled evaluation, not as a certified access-control system. The remaining work is a clean physical Raspberry Pi measurement, balanced ethnicity replication and consented doorway/PAD validation. The original dissertation's caution regarding deployment remains appropriate.

## References

- Aravindan, G. (2022). *The design and feasibility of a Raspberry Pi-based access control security system using facial recognition*. BEng dissertation, City, University of London.
- Dalal, N. and Triggs, B. (2005). Histograms of oriented gradients for human detection. CVPR.
- LeCun, Y., Bengio, Y. and Hinton, G. (2015). Deep learning. *Nature*, 521, 436–444.
* Grother, P., Ngan, M., Hanaoka, K. (2019). *Face Recognition Vendor Test Part 3: Demographic Effects.* NISTIR 8280.
* Huang, G. et al. (2007). *Labeled Faces in the Wild.* UMass Amherst TR 07-49.
* King, D. (2009). *Dlib-ml: A Machine Learning Toolkit.* JMLR 10.
* Kumar, N. et al. (2009). *Attribute and Simile Classifiers for Face Verification.* ICCV.
* Liu, Z. et al. (2015). *Deep Learning Face Attributes in the Wild.* ICCV (CelebA).
* Owen, A. (2007). *The Pigeonhole Bootstrap.* Annals of Applied Statistics 1(2).
* Robinson, J. et al. (2020). *Face Recognition: Too Bias, or Not Too Bias?* CVPR Workshops (BFW).
* Sengupta, S. et al. (2016). *Frontal to Profile Face Verification in the Wild.* WACV (CFP).
* Wang, M. et al. (2019). *Racial Faces in-the-Wild.* ICCV (RFW).
* Zhong, Y. et al. (2021). *SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition.* IEEE TIP.

## Supplementary evidence

[Full findings](findings.md) · [Generated tables](tables.md) · [Raw aggregate results](results/) · [Audit](audit/AUDIT.md) · [Dataset licences](../DATA_LICENSES.md) · [Pi protocol](../pi/README.md).

Source snapshot: [audited benchmark commit fc16bed](https://github.com/Ghobi-A/Facial-Recognition-Smart-Lock/commit/fc16bed16f3e921702bb01476bcd73506c3268e1). Numerical results are transcribed from the generated tables and findings; this manuscript is not an independent replication or peer-reviewed publication.
