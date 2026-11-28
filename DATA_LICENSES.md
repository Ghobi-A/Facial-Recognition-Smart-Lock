# Data and model provenance

The **code** in this repository is MIT-licensed (see [LICENSE](LICENSE)). The MIT licence does
**not** cover the datasets or model weights below. None of them are committed to this
repository. They are downloaded at run time into `.edgeauth-study/` (which Git ignores), and
each comes with its own terms. Check those terms before using them, especially for any
commercial purpose.

## Datasets

| Dataset | Source used by `edgeauth-study` | Integrity | Terms (summary; the source's own wording governs) |
|---|---|---|---|
| **LFW** images + View 2 `pairs.txt` | figshare mirror used by scikit-learn (`ndownloader.figshare.com/files/5976018`, `/5976006`); original: vis-www.cs.umass.edu/lfw | archive extracted as published; manifest SHA-256 recorded in each results file | Released for research. Images are web photos whose copyright stays with the photographers. |
| **LFW attributes** (Kumar et al., 2009) | cs.columbia.edu/CAVE/databases/pubfig/download/lfw_attributes.txt | as published | Research use. Labels are *classifier outputs*, not ground truth. |
| **CFP** (Sengupta et al., 2016) | `http://www.cfpw.io/cfp-dataset.zip` (the host has no HTTPS) | **SHA-256 pinned** in `datasets/builders.py` | Non-commercial research use. |
| **CelebA** test split (Liu et al., 2015) | Hugging Face mirror `flwrlabs/celeba`, **revision pinned** (`2d738f56…`) | **SHA-256 pinned per parquet shard** | CelebA's agreement: non-commercial research only, no redistribution. Using a mirror doesn't change the original terms. Users must accept the CelebA agreement at mmlab.ie.cuhk.edu.hk/projects/CelebA.html. |
| **RFW** (Wang et al., 2019) | not downloaded; supplied via `--source` after approval | – | By request, research only. |
| **BFW** (Robinson et al., 2020) | not downloaded; supplied via `--source` after approval | – | By request, research only. |

## Model weights

| Model | Source | Integrity | Licence | Training data (as stated by the source) |
|---|---|---|---|---|
| YuNet face detector (2023mar) | OpenCV Zoo, pinned commit `48b10fa5` | SHA-256 pinned | MIT | not stated on the model card |
| SFace recogniser, FP32 + INT8 (2021dec) | OpenCV Zoo, pinned commit `48b10fa5` | SHA-256 pinned | Apache-2.0 | **not stated on the model card**. The SFace paper trains on CASIA-WebFace and MS1M, both celebrity datasets that may overlap with LFW, CFP and CelebA identities (see the report's threats to validity). |
| anti-spoof-mn3 (lab only, not used in the study) | OpenVINO Open Model Zoo 2022.1 | SHA-384 pinned | per Open Model Zoo | – |
| dlib ResNet face embedding (2017), via `face_recognition_models` | PyPI / GitHub (ageitgey) | package version | dlib's author released the weights into the public domain | About 3M images, 7,485 identities from FaceScrub, VGG Face and web scraping. **LFW identities were deliberately excluded** (dlib-models README). Overlap with CFP and CelebA identities is not documented. |

## Personal data

* Every dataset above contains images of identifiable people, which is biometric data under
  UK GDPR Art. 9 once processed for identification. This repository commits **only
  aggregate statistics and charts**. No images, embeddings, manifests (which contain names)
  or per-person results are committed.
* The verification lab is intended for **consenting participants only**. Its templates are
  encrypted at rest (see the main README).
