# Pneumonia Detection on Chest X-rays: Confounding, Shortcut Learning and Per-View Evaluation

A reproducible PyTorch pipeline for **binary pneumonia classification on frontal chest radiographs** (RSNA Pneumonia Detection Challenge data), built around one question that matters for medical software:

> *Does the model detect pneumonia, or does it detect something that merely correlates with pneumonia?*

The project goes beyond a single accuracy figure. It documents a **confounder in the data** (the radiographic view position, AP vs PA), measures how the model depends on it, tests three mitigation strategies under controlled conditions, audits the model with Class Activation Maps, and closes with a **risk analysis written in the language of ISO 14971**. The code is organised as a small software package with an automated test suite whose tests are traceable to explicit requirements.

> **Not a medical device.** This is a research and educational project. It has not been clinically validated and must not be used for diagnosis, triage or any patient-care decision. See [Intended use and risk analysis](#7-intended-use-and-risk-analysis).

> **In plain words**
> This project trains a neural network to flag chest X-rays that may show pneumonia. While exploring the data, I found that the model could take a shortcut: the type of X-ray (portable bedside images vs. standing ones) is linked to how often pneumonia appears, so the model can score well without really looking at the lungs. I measured how much the model relied on this, tested three ways to reduce it, and checked where the model looks. I also wrote a risk analysis, using the structure of ISO 14971 as a guide. This is a learning project, not a medical device, and it has not been tested on data from other hospitals.

---

## Table of contents

1. [Key findings](#1-key-findings)
2. [Clinical background and problem statement](#2-clinical-background-and-problem-statement)
3. [Data](#3-data)
4. [Exploratory data analysis: what I found and why it matters](#4-exploratory-data-analysis-what-i-found-and-why-it-matters)
5. [Methods and design decisions](#5-methods-and-design-decisions)
6. [Experiments and results](#6-experiments-and-results)
7. [Intended use and risk analysis](#7-intended-use-and-risk-analysis)
8. [Limitations and future work](#8-limitations-and-future-work)
9. [Software quality: repository, tests and traceability](#9-software-quality-repository-tests-and-traceability)
10. [How to reproduce](#10-how-to-reproduce)
11. [References](#11-references)
12. [Context, license and acknowledgements](#12-context-license-and-acknowledgements)

---

## 1. Key findings

1. **The dataset contains a strong confounder.** Pneumonia prevalence is **38%** among AP (antero-posterior, typically bedside/portable) radiographs but only **9%** among PA (postero-anterior, standing) radiographs. A model can therefore gain accuracy by learning "this looks like a portable AP film" instead of learning the disease.
2. **A single global threshold hides a large failure.** In an exploratory run (validation set), one threshold gave a recall of **0.96 on AP but only 0.66 on PA**, with a false-positive rate of 59% on AP. The overall metrics looked acceptable; the subgroup metrics did not.
3. **Per-view decision thresholds fix the imbalance without retraining.** Choosing one threshold per view position at a common recall target (0.85) equalised sensitivity across views. On the held-out test set the recall was **0.84 (AP) and 0.84 (PA)** for the baseline model.
4. **Balanced sampling reduces the confounder but hurts the model.** Sampling the four groups (AP/PA × positive/negative) equally cut the AP/PA dependence by about half, but lowered the AUC from 0.880 to 0.834 on validation, in two independent runs.
5. **A border crop to remove text markers is inconclusive.** One run suggested a benefit; a second did not reproduce it. Re-training the *same* baseline configuration changed the false-positive rate by about **4 percentage points**, more than the effect being claimed. Conclusions from a single training run per configuration are not reliable.
6. **Main residual error source:** distinguishing pneumonia from other lung abnormalities. In a small exploratory check, the baseline's six most confident false positives were all patients labelled "No Lung Opacity / Not Normal".

**Recommended configuration (simplest model with no demonstrated disadvantage):** ImageNet-pretrained ResNet18 on the full 224×224 image, with per-view thresholds chosen on the validation set.

---

## 2. Clinical background and problem statement

Chest radiography is the first-line imaging test for suspected pneumonia, but interpretation requires trained specialists and is affected by image quality, patient positioning and clinical context. A software tool that prioritises radiographs likely to contain a pneumonia-like opacity could, in principle, support **worklist triage**. This project studies the machine-learning component of such a tool.

**Task.** Given a frontal chest radiograph, estimate the probability that it contains a radiologist-annotated opacity suggestive of pneumonia (binary classification).

**Why the original challenge is different.** The RSNA challenge asked participants to *localise* opacities with bounding boxes (object detection). Here the boxes are used only for analysis and for checking where the model looks; the model itself is trained on the image-level label.

**What the label means.** The annotations mark pulmonary opacities that *may represent pneumonia in an appropriate clinical setting* [Shih et al., 2019]. The label is therefore "radiographic opacity suggestive of pneumonia", **not a confirmed clinical diagnosis**. This distinction matters for the interpretation of every result below.

---

## 3. Data

| Item | Value |
|---|---|
| Source | RSNA Pneumonia Detection Challenge (Kaggle), derived from the NIH ChestX-ray8 collection with expert annotations [Shih et al., 2019] |
| Patients used | 26,684 (one frontal radiograph each, DICOM, 1024×1024) |
| Label rows | 30,227 (one row per bounding box, so patients with several boxes appear more than once) |
| Positive patients | 6,012 (22.5%) |
| Detailed classes | Normal 8,851 · No Lung Opacity / Not Normal 11,821 · Lung Opacity 6,012 |
| View position | AP 45.6% · PA 54.4% |

**The data are not included in this repository.** They must be downloaded from Kaggle after accepting the competition rules (see [How to reproduce](#10-how-to-reproduce)). Patient identifiers in the files are random UUIDs.

**Split.** Patients (not rows) are divided into train / validation / test = 70% / 15% / 15% (18,678 / 4,003 / 4,003), **stratified on target × view position**, so that all three sets have the same pneumonia rate (22.5%) and the same AP share (45.6%). The split is created once with a fixed seed and stored.

---

## 4. Exploratory data analysis: what I found and why it matters

| Finding | Why it matters | Action taken |
|---|---|---|
| 30,227 rows but 26,684 patients | A patient with two opacities appears twice. Counting rows inflates positives and, if rows were split, would put the same patient in train and test (**data leakage**). | Everything is counted and split **per patient**. |
| 22.5% positives | A model that always answers "negative" is 77.5% accurate. Accuracy is misleading. | Report recall, precision, false-positive rate and AUC; weight the positive class in the loss; stratified split. |
| 44% of patients (57% of negatives) are "No Lung Opacity / Not Normal" | The negative class is not "healthy": it contains other abnormalities that can resemble pneumonia. | The label ambiguity is stated as a limitation and a hazard (H4). |
| Pneumonia prevalence 38% (AP) vs 9% (PA) | **Confounder.** View position predicts the label without any disease signal. | Evaluate every model **per view**; test mitigation strategies; audit with CAM. |
| Pneumonia rate 21.7% (F) vs 23.1% (M) | No relevant sex effect. | None. |
| 5 implausible ages (148–155 years), all negative | Data-entry errors. Negligible, and age is not a model input. | Set to missing. |
| All images 1024×1024, 8-bit | No special handling of image sizes. | None. |
| 9,555 boxes on 6,012 positive patients: 1 box (43.5%), 2 boxes (54.3%), 3–4 boxes (2.2%) | Typically one opacity per lung. | Informs the analysis of CAMs. |
| Median box area ≈ 6% of the image; smallest box 40 px wide | After resizing to 224 px (factor 0.22) the smallest opacities shrink to about 9 px. | Documented as a limitation (H6). |
| Box centres form two clouds (one per lung), mid-lower zone, empty centre | Anatomically plausible; gives an expectation for where a correct model should look. | Used when reading CAMs. Horizontal flipping is **not** used for augmentation, because the anatomy is not left–right symmetric. |
| Text markers ("PORTABLE", "SUPINE", laterality letters) are burned into many images, mostly near the borders | A model could read the text instead of the lungs. | Border-crop experiment; CAM audit. |

---

## 5. Methods and design decisions

### 5.1 Pipeline

```
DICOM (1024²) → resize to 224² (uint8) → normalise with train-set mean/std
              → ResNet18 (ImageNet-pretrained, 1 channel, 1 output logit)
              → probability → per-view threshold → decision
```

### 5.2 Decisions and their rationale

| Step | Choice | Rationale |
|---|---|---|
| Split | Per patient, stratified on target × view, fixed seed, saved to file | Prevents leakage; makes subgroup comparisons fair; keeps the test set identical across runs. |
| Resize | 1024 → 224 with area interpolation, stored as `uint8` | 224 px is the resolution for which standard pretrained networks are designed and cuts memory and compute about 20×. `uint8` storage is 4× smaller than float. |
| Normalisation | Mean 0.4898, std 0.2472, **computed on the training set only** and then frozen | Statistics from validation/test data would leak information about them into training. |
| Architecture | ResNet18 [He et al., 2016], pretrained on ImageNet | Transfer learning is far more effective than training from scratch on ~19k images. The first convolution is adapted to one channel by **summing the three colour-channel filters**, which keeps the pretrained knowledge (a grayscale image behaves like an RGB image with three identical channels). |
| Loss | Binary cross-entropy with `pos_weight ≈ 3.4` (negatives / positives in train) | Makes errors on the rarer positive class count proportionally more. |
| Optimiser | Adam, learning rate 1e-4, batch 64, mixed precision on GPU | Small learning rate to *refine* pretrained weights rather than overwrite them. |
| Regularisation | Early stopping on validation loss (patience 4, max 15 epochs); the best epoch is restored | The validation loss rises well before the training loss stops improving: the model overfits quickly. |
| Augmentation | Rotation ±5°, translation 5%, scale 0.9–1.1, **training only**; no horizontal flip | Realistic positioning variability; flipping would create anatomically impossible images (e.g. heart on the right). |
| Decision rule | **One threshold per view position**, chosen on the validation set as the highest threshold reaching a target recall of 0.85 | Probabilities are systematically higher for AP images; a single threshold would flag too many AP and miss too many PA cases. The recall target is illustrative; a real one must come from clinical requirements. |

### 5.3 Metrics

- **AUC**: threshold-independent measure of how well the model *ranks* patients. Computed overall and per view.
- **Recall (sensitivity)**: fraction of positive patients found. The primary safety metric.
- **False-positive rate**: fraction of negatives flagged. Compared **at equal recall** across models, so that a model is better only if it produces fewer false alarms for the same number of pneumonias found.
- **Precision (positive predictive value)**: depends on prevalence, so it is lower in PA (9% prevalence) than in AP (38%) even for an equally good classifier. Always read it per view.
- **Mean probability assigned to negatives**, per view, and its **AP/PA ratio**: a direct diagnostic of the confounder. For a model that ignored view position, negatives would receive similar probabilities in both views.

### 5.4 Trade-offs of the main choices

| Choice | Advantages | Drawbacks |
|---|---|---|
| Transfer learning (ResNet18) | Strong results with modest data and compute; well understood; easy to audit. | ImageNet features are not medical; a larger or domain-specific model might do better. |
| 224 px input | Fast, low memory, compatible with pretrained weights. | Small opacities lose detail (about 9 px at worst). |
| Per-view thresholds | No retraining; transparent; equalises sensitivity across views; view position is known at acquisition time. | Moves errors between groups rather than removing them; needs per-view calibration; thresholds tuned on validation are slightly optimistic. |
| Balanced sampling | Directly attacks the confounder (AP/PA ratio of the mean probability on negatives falls from ≈2.7 to ≈1.3). | Rare PA positives are re-drawn many times per epoch and memorised; AUC drops. |
| Border crop (190 px) | Cheap; removes part of the text markers. | Removes only some markers; may cut lung margins; no reliable benefit shown. |
| Class Activation Maps | Free (no extra model); shows where the model looks; can reveal shortcuts. | Coarse (7×7 grid upsampled); a qualitative audit on few images, not a statistical proof; shows correlation with the output, not causal importance. |

---

## 6. Experiments and results

**Protocol.** One change at a time; identical seed, optimiser and stopping rule; all decisions on the validation set; the test set is used only for the final comparison. All models are compared at the **same target recall (0.85 in each view)**, with thresholds chosen on validation.

### 6.1 Validation set (4,003 patients)

| Model | AUC (all / AP / PA) | False-positive rate at recall 0.85 (all / AP / PA) | AP/PA ratio of mean probability on negatives |
|---|---|---|---|
| **Baseline** | **0.880** / 0.835 / 0.852 | **0.320** / 0.365 / 0.294 | 2.66 |
| Balanced sampling | 0.834 / 0.814 / 0.826 | 0.354 / 0.387 / 0.335 | **1.33** |
| Border crop | 0.877 / 0.831 / 0.847 | 0.347 / 0.369 / 0.335 | 2.59 |

### 6.2 Test set (4,003 patients; thresholds taken from validation)

| Model | AUC (all / AP / PA) | Recall (all / AP / PA) | False-positive rate (all / AP / PA) | Precision (all / AP / PA) |
|---|---|---|---|---|
| **Baseline** | 0.878 / 0.822 / 0.865 | 0.841 / 0.843 / 0.837 | 0.313 / 0.386 / 0.272 | 0.439 / 0.576 / 0.240 |
| Border crop | 0.875 / 0.823 / 0.851 | 0.851 / 0.851 / 0.851 | 0.343 / 0.382 / 0.320 | 0.419 / 0.580 / 0.214 |

The balanced-sampling model is not evaluated on the test set, because it was clearly inferior on validation.

### 6.3 Interpretation

- **The model has real discriminative ability** (AUC ≈ 0.88 overall, 0.82–0.87 within each view), and the ordering of patients within a view is informative. The overall AUC is higher than the within-view values partly because the confounder helps: AP images have both higher prevalence and higher scores.
- **The thresholds generalise to the test set,** with recall within about one percentage point of the 0.85 target (0.841 for the baseline). The small shortfall is the expected cost of tuning on validation data.
- **Operating-point meaning at recall ≈ 0.85:** roughly one in three non-pneumonia patients is flagged, and the positive predictive value is about 0.44 overall, **only about 0.21–0.24 in PA**, where pneumonia is rare. In practice a large share of alerts in PA would be false.
- **Balanced sampling is a real but costly mitigation.** It reduces dependence on view position yet loses ranking quality. This pattern appeared in two independent runs and is the most robust negative result of the project.
- **The border crop shows no demonstrable benefit.** Its false-positive rate was lower than the baseline's in the first run and higher in the second. The baseline's own false-positive rate moved from 0.363 to 0.320 between two trainings of the *same* configuration. **Differences of 2–4 points are within training-to-training variability** and must not be interpreted as effects.

### 6.4 The single-threshold failure (exploratory run, validation set)

In an earlier exploratory run, the baseline with one Youden-optimal threshold (0.391) gave:

| Group | Recall | False-positive rate | Mean probability on negatives |
|---|---|---|---|
| AP | 0.960 | 0.592 | 0.479 |
| PA | 0.660 | 0.135 | 0.153 |

Negatives were given about three times higher probability in AP than in PA, and the model missed one pneumonia in three in PA while flagging 59% of healthy AP patients. With per-view Youden thresholds (AP 0.775, PA 0.267) false-positive rates became 0.21 in both views, at recall 0.70 (AP) and 0.76 (PA). Note that this **moves errors between groups; it does not reduce them.** Only a better model (higher AUC within each view) can do that. These numbers come from an exploratory notebook run and are not produced by `scripts/run_experiments.py`.

### 6.5 Interpretability audit with CAM (exploratory, qualitative)

Class Activation Maps [Zhou et al., 2016] weight the last convolutional feature maps by the weights of the final linear layer, producing a coarse map of the regions that raised the pneumonia score. They were inspected on 16 randomly chosen validation cases from an earlier training run, plus the six highest-probability baseline false positives.

- **True positives:** the attention mostly falls inside the annotated boxes. In one case (probability 0.40) it fell on the burned-in text "AP PORTABLE": a right answer for a questionable reason.
- **False positives:** in one case (probability 0.78) the attention fell on the text "L / SUPINE / PORTABLE", a visible shortcut. In total, 2 of the 16 cases attended text markers.
- **False negatives:** the attention is diffuse and the opacities are small.
- **Six most confident baseline false positives:** all six belong to "No Lung Opacity / Not Normal", and the attention was on the lungs, not on text markers.

**Caveats:** sixteen cases are an illustration, not a statistical estimate of how often shortcuts are used. CAMs are low resolution and describe where the output is sensitive, not causal evidence. Models differ slightly between runs. Available utilities are in `src/pneumonia/interpret.py`.

---

## 7. Intended use and risk analysis

This section applies the structure of risk management (ISO 14971) to the project. It is **illustrative**: severity and probability judgements are my own qualitative estimates and would need clinical input, and nothing here constitutes a regulatory submission.

### 7.1 Intended use (hypothetical)

*Decision-support software to prioritise frontal chest radiographs likely to contain an opacity suggestive of pneumonia in a radiology worklist. Every image is still read by a qualified radiologist. The output is a probability and a flag, not a diagnosis.*

### 7.2 Not intended for

Diagnosis or exclusion of pneumonia; use without human review; paediatric patients (not represented in the data in a controlled way); images other than frontal chest radiographs; any institution or scanner not covered by a local validation.

### 7.3 Hazard analysis

| ID | Hazard | Hazardous situation and potential harm | Indicative severity | Mitigation in this project | Residual risk / gap |
|---|---|---|---|---|---|
| H1 | Missed pneumonia (false negative), especially in PA images | Low score on a true case → delayed review and treatment | Serious | Per-view thresholds at a recall target; recall reported per view; use limited to triage | About 15% of positives still missed at the 0.85 target; the target is not guaranteed on new data (0.841 on test) |
| H2 | False alarms | About 31–34% of non-pneumonia patients flagged; PPV ≈ 0.44 overall, ≈ 0.2 in PA → extra workload, alert fatigue, loss of trust | Minor to moderate | Precision and false-positive rate reported per view; operating point explicit | High; depends on the clinical workflow |
| H3 | Shortcut learning (view position, text markers) | Good aggregate metrics but poor behaviour on other sites or acquisition conditions | Serious | Subgroup evaluation; CAM audit; balanced sampling and border crop tested | Not eliminated (AP/PA ratio ≈ 2.7–2.8 persists); no external validation |
| H4 | Ambiguous label (opacity ≠ confirmed pneumonia; "Not Normal" class) | Other conditions flagged as pneumonia; clinicians may misread the output as a diagnosis | Moderate | Label definition stated; the three classes analysed; intended use excludes diagnosis | Not addressed by modelling (3-class training is future work) |
| H5 | Dataset shift | Different scanners, protocols, populations or prevalence reduce performance without warning [Zech et al., 2018] | Serious | Documented; test set kept separate | No external validation; no monitoring |
| H6 | Small opacities lost by downsampling | Subtle early disease missed | Serious | Documented | Recall on small opacities not measured |
| H7 | Over-reliance on the output (automation bias) or use as a diagnostic tool | Reduced vigilance; missed disease | Serious | Intended use and limitations stated; output defined as a probability | No user interface or human-factors evaluation |
| H8 | Software defect or data leakage | Inflated or wrong performance estimates reach a decision | Serious | Automated tests tied to requirements; fixed seeds; split stored on disk; statistics frozen from training data; test set held out | Informal verification; no formal software life-cycle documentation |
| H9 | Privacy | Patient data exposure | Serious | No data or models in the repository (`.gitignore`); identifiers are random UUIDs | Depends on the provider's de-identification |

### 7.4 Regulatory context (for orientation only)

- Under the EU Medical Device Regulation 2017/745, software that provides information used for diagnostic decisions is generally classified **at least Class IIa** (Annex VIII, Rule 11; see MDCG 2019-11 for guidance). The rule text should be checked in its current version.
- **IEC 62304** (software life-cycle processes) assigns each software system a safety class A, B or C based on the worst-case harm it could contribute to, and the class determines the amount of planning, design, testing and documentation required. **ISO 14971** governs risk management and **ISO 13485** the quality-management system.
- FDA, Health Canada and the MHRA have published guiding principles for **Good Machine Learning Practice**, including independence of training and test data, representative data, evaluation under clinically relevant conditions and monitoring of deployed models. The IMDRF issued a final version in 2025.
- Reporting follows the spirit of the **CLAIM** checklist for AI in medical imaging [Mongan et al., 2020], which asks for items such as data partitions, model-selection method, measures of uncertainty and external validation; the last two are listed as gaps below.

This project applies some of these practices (patient-level independent test set, subgroup evaluation, documented risks, traceable tests). **It is not compliant with these standards and makes no such claim.**

---

## 8. Limitations and future work

**Limitations**

1. **Single data source, no external validation.** Performance on other institutions is unknown and may be lower [Zech et al., 2018].
2. **One training run per configuration.** No confidence intervals; training-to-training variability is of the same order as some of the effects examined.
3. **The test set was inspected in two end-to-end runs.** Model and threshold choices were made on validation, but the test estimates are probably slightly optimistic.
4. **Thresholds are tuned on one validation set** and the recall target (0.85) is arbitrary.
5. **Label quality.** Labels indicate suggestive opacities, not confirmed pneumonia, and the negative class contains other pathologies.
6. **Resolution.** 224 px limits the detection of small opacities.
7. **Partial shortcut control.** The crop removes only some text markers; CAM is a qualitative audit.
8. **Exploratory results** in sections 6.4 and 6.5 come from notebook runs, not from the reproducible script.
9. **No comparison with radiologists** and no calibration analysis.

**Future work, in order of expected value**

1. Repeat baseline and crop with **several seeds** and report mean ± standard deviation and bootstrap confidence intervals, to settle the crop question.
2. **External validation** on data from another institution.
3. **Three-class training** (Normal / Not Normal / Lung Opacity) to address the main error source.
4. **Lung segmentation** to mask everything outside the lungs and remove text markers properly.
5. **Higher input resolution** (e.g. 512 px) and measurement of recall by opacity size.
6. **Group-robust training** (worst-group objectives such as group DRO [Sagawa et al., 2020]) as a principled alternative to simple balanced sampling.
7. **Calibration analysis** and a **human-factors view** of how the probability should be presented.

---

## 9. Software quality: repository, tests and traceability

```
pneumonia-cxr-triage/
├── README.md
├── config.yaml                  # all settings in one place
├── pyproject.toml               # package metadata, pytest configuration
├── requirements.txt
├── src/pneumonia/
│   ├── config.py                # reads config.yaml, derives paths and sizes
│   ├── data.py                  # patient table, split, preprocessing, normalisation, datasets
│   ├── model.py                 # adapted ResNet18
│   ├── train.py                 # training loop, early stopping, checkpoints
│   ├── evaluate.py              # thresholds, per-view metrics
│   └── interpret.py             # Class Activation Maps
├── scripts/run_experiments.py   # full pipeline with one command
└── tests/                       # 32 automated tests (pytest)
```

**Design principles.** Each module has one responsibility; functions receive their inputs as arguments instead of reading global state; the logic that decides correctness (split, normalisation statistics, thresholds, sampler) is implemented as **pure functions** so that it can be tested in isolation on synthetic data; every expensive step is cached and reloaded; seeds are fixed.

**Requirement-to-test traceability**

| Requirement | Test file |
|---|---|
| A patient never appears in more than one split; nobody is lost | `test_split.py` |
| Split is 70/15/15, stratified on target and view, reproducible with the same seed | `test_split.py` |
| Normalisation statistics are correct, independent of chunking, and frozen once computed on the training set | `test_normalization.py` |
| The chosen threshold reaches the target recall, in each view separately | `test_threshold.py` |
| Each image is compared with the threshold of its own view; the boundary is inclusive | `test_threshold.py` |
| The metric report shows the AP/PA confounder and survives edge cases (no positive predictions, perfect classifier) | `test_threshold.py` |
| The model outputs one logit per image for full and cropped inputs; same seed gives same initial weights | `test_model_and_data.py` |
| Positive-class weight equals negatives / positives | `test_model_and_data.py` |
| No augmentation at evaluation; augmentation is random in training; normalisation is applied | `test_model_and_data.py` |
| The balanced sampler gives equal total probability to each of the four groups | `test_sampler.py` |
| Configuration-derived values are consistent | `test_config.py` |

---

## 10. How to reproduce

**Prerequisites:** a Kaggle account with the [competition rules](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules) accepted; a Kaggle API token; a GPU runtime (the project was developed on a free Colab T4); about 200 MB of persistent storage for results and checkpoints, and about 6 GB of local disk for the raw data.

In Google Colab, store the token as a secret named `KAGGLE_API_TOKEN` (with notebook access enabled), then:

```python
!git clone https://github.com/noemiriana/pneumonia-cxr-triage.git
%cd pneumonia-cxr-triage
!pip install -q -r requirements.txt kaggle -e .
```

```python
import os
from google.colab import drive, userdata

drive.mount("/content/drive")
os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
```

```python
!pytest -q                              # 32 tests: run them before spending GPU time
!python scripts/run_experiments.py      # data, three experiments, validation and test tables
```

The first run downloads the data, preprocesses the images and trains three models (about 30–40 minutes on a T4). Later runs reload every saved step; add `--retrain` to train again. Settings (paths, batch size, learning rate, augmentation, recall target) are in `config.yaml`. Result tables are saved as CSV files in the `results/` folder of the project directory. Because of mixed-precision training and GPU non-determinism, re-training can change AUC by about ±0.01 and false-positive rates by a few points (see section 6.3).

---

## 11. References

**Data and task**

- Shih G, Wu CC, Halabi SS, et al. Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia. *Radiology: Artificial Intelligence*. 2019;1(1):e180041. doi:10.1148/ryai.2019180041

**Confounding, shortcuts and subgroup failures**

- Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. *PLOS Medicine*. 2018;15(11):e1002683. doi:10.1371/journal.pmed.1002683
- DeGrave AJ, Janizek JD, Lee S-I. AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*. 2021;3:610–619. doi:10.1038/s42256-021-00338-7
- Geirhos R, Jacobsen J-H, Michaelis C, Zemel R, Brendel W, Bethge M, Wichmann FA. Shortcut learning in deep neural networks. *Nature Machine Intelligence*. 2020;2(11):665–673. doi:10.1038/s42256-020-00257-z
- Oakden-Rayner L, Dunnmon J, Carneiro G, Ré C. Hidden stratification causes clinically meaningful failures in machine learning for medical imaging. *Proceedings of the ACM Conference on Health, Inference, and Learning (CHIL)*. 2020:151–159. doi:10.1145/3368555.3384468
- Sagawa S, Koh PW, Hashimoto TB, Liang P. Distributionally robust neural networks for group shifts: on the importance of regularization for worst-case generalization. *International Conference on Learning Representations (ICLR)*. 2020. arXiv:1911.08731

**Methods**

- He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. 2016:770–778. doi:10.1109/CVPR.2016.90
- Zhou B, Khosla A, Lapedriza A, Oliva A, Torralba A. Learning deep features for discriminative localization. *IEEE CVPR*. 2016:2921–2929. doi:10.1109/CVPR.2016.319

**Reporting, regulation and standards**

- Mongan J, Moy L, Kahn CE Jr. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): a guide for authors and reviewers. *Radiology: Artificial Intelligence*. 2020;2(2):e200029. doi:10.1148/ryai.2020200029 (updated: *Radiology: Artificial Intelligence*. 2024;6(4):e240300)
- U.S. FDA, Health Canada, MHRA. *Good Machine Learning Practice for Medical Device Development: Guiding Principles*. October 2021 (final IMDRF version, January 2025).
- Regulation (EU) 2017/745 on medical devices, Annex VIII (classification rules, Rule 11), and MDCG 2019-11, *Guidance on Qualification and Classification of Software in Regulation (EU) 2017/745 and 2017/746*.
- IEC 62304:2006+AMD1:2015, *Medical device software: software life cycle processes*.
- ISO 14971:2019, *Medical devices: application of risk management to medical devices*.
- ISO 13485:2016, *Medical devices: quality management systems*.

---

## 12. Context, license and acknowledgements

- The initial pipeline was inspired by the Udemy course *Deep Learning with PyTorch for Medical Image Analysis*. The confounding analysis, per-view evaluation, experiments, CAM audit, risk analysis, test suite and package structure are extensions developed for this repository.
- The images come from the NIH ChestX-ray8 collection as re-annotated and distributed for the RSNA Pneumonia Detection Challenge; use of the data is subject to the Kaggle competition rules. No data or trained model weights are distributed here. This repository contains no competition data (images, labels or patient identifiers); it contains only code and documentation.
- Code released under the **MIT License** (see `LICENSE`).
