# InstruPhys-DynaX

Code, notebooks and saved experiment artifacts for the paper **"InstruPhys-DynaX: Dynamic Multi-Scale Feature Fusion and Uncertainty-Aware Detection of Physics Laboratory Instruments"**.

The project detects 20 classes of physics-laboratory instruments in photographs. It builds on **YOLOv11s**, adds channel-spatial attention and input-dependent multi-scale feature fusion (**DynaX**), and uses a three-model deep ensemble with normalized predictive entropy to decide which detections to accept and which to refer for verification.

> **Read this first.** In our experiments the DynaX modules do **not** improve detection accuracy over a YOLOv11s baseline trained with the same protocol, and the ensemble uncertainty shows no architecture-specific advantage over a YOLOv11s seed ensemble. The repository documents this result in full; see [Main results](#main-results) and the paper.

---

## Contents

- [Dataset](#dataset)
- [Repository layout](#repository-layout)
- [Reproducing the main experiment](#reproducing-the-main-experiment)
- [What the main notebook does](#what-the-main-notebook-does)
- [Main results](#main-results)
- [Other experiment threads](#other-experiment-threads)
- [Security: API keys](#security-api-keys)
- [Known limitations](#known-limitations)
- [Citation, license and contact](#citation-license-and-contact)

---

## Dataset

|            |                                                                              |
| ---------- | ---------------------------------------------------------------------------- |
| Images     | 3,048 (train 2,134 / val 610 / test 304)                                     |
| Instances  | 5,185 bounding boxes (3,617 / 1,043 / 525)                                   |
| Classes    | 20 physics-laboratory instruments                                            |
| Archive    | Mendeley Data: <https://data.mendeley.com/datasets/ywth33dpww/3> (CC BY 4.0) |
| Annotation | Roboflow, workspace `team-rahman`, project `physics_lab_apparatus-kzk1d`     |

The dataset is **not** stored in this repository. The notebooks download it from Roboflow (the main notebook uses **dataset version 11**; the earlier YOLOv8/v9/v11 notebooks use **version 7**).

Some label files contain polygons instead of boxes. The main notebook converts polygons to boxes before training and evaluation, so all 304 test images (525 instances) are used by both the Ultralytics validator and the ensemble evaluator.

**Train–test overlap.** 22 of 304 test images (7.2 %) share a source photograph with a training image, and 35 (11.5 %) are within 25 bits of a training image in a 256-bit difference hash. The main notebook includes a leakage check and a leakage-free re-evaluation (see below).

---

## Repository layout

```
InstruPhys-DynaX/
├── InstruPhys_DynaX/
│   └── InstruPhys_DynaX.ipynb      # main study: DynaX model, training, ablation, ensemble uncertainty, leakage audit
├── Yolov9/                         # earlier YOLOv9 notebook + saved weights, curves, confusion matrices
├── yoloV8/                         # earlier YOLOv8 notebook + saved run (yolov8_pysics2/)
├── yolov11_pysics/                 # earlier YOLOv11 notebook + saved run
├── Mobilenetv3 and resnet50 code/  # image-level classifier experiment (MobileNetV3, ResNet50)
├── mobile netv3/, resnet50/        # saved classifier weights and metric plots
├── v11+gemeni/                     # YOLO + Gemini prototype (Final_LLM.ipynb) with example outputs
├── ablation_Study/                 # explanation-quality ablation script (YOLO+Gemini vs no-YOLO vs YOLO-only)
└── experiment.py                   # standalone CLI: train / eval / ensemble (simpler, separate implementation)
```

Notes:

- The **main notebook is self-contained.** Its source modules (`dynax.py`, `dynax_metrics.py`, `dynax_ensemble.py`, `dynax_eval.py`, `dynax_viz.py`, `run_one.py`) are written to `/kaggle/working` by notebook cells in Section 2. There is no separate package to install.
- The notebooks are stored **with their outputs** (the main notebook is about 11 MB), so the printed tables can be inspected without re-running anything.
- The folders `Yolov9/`, `yoloV8/` and `yolov11_pysics/` contain trained weights (`best.pt`, `last.pt`), so the repository is large (about 500 MB).

---

## Reproducing the main experiment

The main notebook was developed for **Kaggle with a GPU T4 x2** session. The full run (16 training runs) takes roughly **8–9 hours**, so it needs a persistent session (or resuming from `/kaggle/working`; finished runs leave a DONE marker and are skipped on restart).

1. Create a Kaggle notebook with **GPU T4 x2** and internet enabled, and upload `InstruPhys_DynaX/InstruPhys_DynaX.ipynb`.
2. Provide your Roboflow API key **as a secret**, not in the notebook (see [Security](#security-api-keys)).
3. Run the notebook top to bottom. Section 4 (smoke tests) must print `OK` before the long training in Section 5.
4. Outputs are written to `/kaggle/working` (`runs_v5/`, `logs_v5/`, CSV tables, figures, `all_results.txt`).

Software: Python 3, PyTorch with CUDA, `ultralytics` (developed with 8.4.x), `roboflow`, `numpy`, `pandas`, `scipy`, `matplotlib`, `opencv-python`, `Pillow`. The notebook installs what it needs in Section 1. No dependency lockfile is provided; pin the versions printed in the notebook output if you need an exact environment.

Training configuration (all YOLOv11s variants): 640 x 640, 50 epochs, AdamW, learning rate decaying from 1e-3 to 1e-5, one run per GPU.

Seeds: the baseline (A) and the full detector (D) are trained with seeds **42–46**; the single-component ablations (attention only, fusion only) with seeds **42–44**.

---

## What the main notebook does

| Section | Content                                                                                                                                          |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1–3     | Setup, source files, configuration, dataset download, polygon-to-box conversion                                                                  |
| 3b      | Dataset counts per split and class                                                                                                               |
| 3c      | **Leakage check**: shared source photographs and perceptual-hash distance to the nearest training image                                          |
| 4       | Smoke tests: the new modules start close to identity and receive gradients                                                                       |
| 5       | Training of baseline, attention only, fusion only, full detector over several seeds (two GPUs in parallel)                                       |
| 6       | Ablation table (mean ± SD, Welch and exact permutation tests), efficiency (parameters, FLOPs, latency), repeated runs                            |
| 7       | Deep-ensemble uncertainty: ECE, Brier, AURC, error-detection AUROC; validation-selected threshold and selective prediction                       |
| 7c      | Object-level selective prediction, image-level bootstrap intervals, sensitivity to the box-association IoU and to unmatched members, error types |
| 7d      | **Leakage-free** re-evaluation (two strictness levels)                                                                                           |
| 7e      | Seed-level analysis over all single models and ensembles, exact permutation tests                                                                |
| 7b      | Class-wise AP@50, confusion matrices, ROC curves                                                                                                 |
| 8       | Qualitative comparison and uncertainty visualisation                                                                                             |

### Method in brief

- **Backbone:** YOLOv11s. The F3, F4 and F5 feature maps are modified before the neck.
- **Adaptive attention:** channel attention followed by spatial attention on each scale.
- **Dynamic fusion:** global-average-pooled descriptors produce softmax weights that combine the scales.
- **Ensemble uncertainty:** K = 3 independently trained models (seeds 42, 43, 44). Detections of different members are associated by class-aware box matching (IoU 0.55). The class scores of each member are normalized to a distribution over the 20 classes, averaged, and the normalized entropy `U_norm = H(p_bar) / log 20` is the uncertainty. A member without a matching box contributes a uniform distribution.
- **Decision rule:** a detection is accepted if `U_norm <= tau`; otherwise it is flagged for verification. `tau` is selected on the **validation** split. The mechanism only flags detections; it does not correct labels.

---

## Main results

All numbers are on the test split (304 images, 525 instances). Mean ± sample SD over seeds; details, tables and caveats are in the paper.

**Detection (Ultralytics validator, 5 seeds)**

| Model                           | mAP@50          | mAP@50–95       |
| ------------------------------- | --------------- | --------------- |
| YOLOv11s (retrained baseline)   | 0.9876 ± 0.0017 | 0.7113 ± 0.0053 |
| InstruPhys-DynaX (single model) | 0.9878 ± 0.0015 | 0.7132 ± 0.0031 |

Welch p = 0.86 / 0.51 and exact permutation p = 0.81 / 0.48: **no detectable difference.** The three-seed ablation attributes no measurable gain to attention or fusion either.

**Cost (single model, batch 1, FP32, Tesla T4)**

|          | Params            | GFLOPs          | Latency               |
| -------- | ----------------- | --------------- | --------------------- |
| YOLOv11s | 9.44 M            | 21.46           | 12.6 ms               |
| DynaX    | 10.63 M (+12.6 %) | 26.08 (+21.5 %) | 16.7 ms (about +33 %) |

The ensemble needs three forward passes.

**Uncertainty and selective prediction**

- ECE is about 0.15 for every model; the ensemble does not improve calibration.
- The DynaX ensemble is not better than a YOLOv11s seed ensemble in Brier score, AURC or error-detection AUROC. Paired bootstrap intervals include zero, and a permutation test over five seeds per architecture finds no uncertainty metric that survives multiplicity correction.
- With the validation-selected threshold (tau = 0.0085) the DynaX ensemble accepts 84.6 % of detections and the selective risk falls from 0.0449 to 0.0221. At object level, 13.0 % of ground-truth objects are referred although correctly detected, and 2.9 % are never detected (referral cannot help with those).
- Removing test images that overlap with the training data changes the detection metrics by at most about 0.003 mAP@50.

**Interpretation.** InstruPhys-DynaX reaches the accuracy of its baseline at a higher cost. The contribution lies in the dataset, the evaluation protocol, and an uncertainty-guided referral mechanism whose benefit is demonstrated for the DynaX ensemble but not shown to depend on the proposed architecture.

> **Reproducibility note.** Retraining the DynaX models with the same seeds does not reproduce the uncertainty metrics and the validation-selected threshold exactly (training is not bit-wise deterministic). The numbers above come from one set of trained runs; re-select `tau` for any newly trained ensemble.

---

## Other experiment threads

These are earlier or adjacent experiments. They were run with different dataset versions, code and evaluation procedures, so **their numbers are not directly comparable** with the main notebook.

| Folder                                                         | Content                                                                                                                                                                                                                                                                                                                                                                 |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Yolov9/`, `yoloV8/`, `yolov11_pysics/`                        | Training notebooks for YOLOv9, YOLOv8 and YOLOv11 on dataset version 7, with weights, `results.csv`, PR/F1 curves and confusion matrices. Rows marked with a dagger in the paper's baseline tables come from these runs.                                                                                                                                                |
| `Mobilenetv3 and resnet50 code/`, `mobile netv3/`, `resnet50/` | Image-level classification: labels are derived from the detection dataset and MobileNetV3 / ResNet50 classifiers are trained; weights and metric plots included.                                                                                                                                                                                                        |
| `v11+gemeni/`                                                  | Prototype that crops YOLO detections and asks a Gemini model for a description and question answering; example images and JSON outputs.                                                                                                                                                                                                                                 |
| `ablation_Study/`                                              | `ablation_Study.py` compares three explanation set-ups (YOLO + Gemini, Gemini without YOLO, YOLO-only labels) with BLEU, ROUGE-L and BERTScore. Usage: see `run.sh`. Needs `GEMINI_API_KEY`, `sacrebleu`, `rouge_score`, `bert_score`.                                                                                                                                  |
| `experiment.py`                                                | Standalone command-line version with `train`, `eval` and `ensemble` sub-commands and `baseline` / `attention` / `full` variants. Its implementation is simpler and **distinct from the main notebook** (different architecture code and evaluation, and different defaults, e.g. `--tau 0.3`, `--iou 0.5`). Paper numbers come from the notebook, not from this script. |

Example for the standalone script:

```bash
python experiment.py train --data data.yaml --variant full --seed 42 --epochs 50
python experiment.py eval --weights runs/dynax/<run>/weights/best.pt --data data.yaml
python experiment.py ensemble --models m1.pt m2.pt m3.pt --source images/ --tau 0.3
```

(Argument names as defined in `experiment.py`; check `python experiment.py <command> -h`.)

---

## Security: API keys

Several notebooks in this repository were committed with **hard-coded Roboflow and Google (Gemini) API keys**. Because the repository is public, treat those keys as compromised:

1. **Revoke or rotate** the Roboflow key and the Google API key now.
2. Remove them from the notebooks and from the **git history** (for example with `git filter-repo` or BFG); deleting them in a new commit is not enough.
3. Read keys from the environment instead. On Kaggle, add them under _Add-ons -> Secrets_:

```python
import os
from kaggle_secrets import UserSecretsClient
RF_KEY = UserSecretsClient().get_secret("ROBOFLOW_API_KEY")        # Kaggle
# RF_KEY = os.environ["ROBOFLOW_API_KEY"]                           # local / Colab
```

For the Gemini scripts use `GOOGLE_API_KEY` / `GEMINI_API_KEY` environment variables. Never commit keys.

---

## Known limitations

- The split was not grouped by source photograph; the leakage-free re-evaluation reduces but does not remove this concern.
- The ensemble was compared with a YOLOv11s seed ensemble, not with other uncertainty estimators (for example MC dropout) or other detector families.

---

## Citation, license and contact

If you use the code or the dataset, please cite the paper (reference to be added when published) and the Mendeley dataset.

```bibtex
@article{rahman_instruphys_dynax,
  title  = {InstruPhys-DynaX: Dynamic Multi-Scale Feature Fusion and Uncertainty-Aware Detection of Physics Laboratory Instruments},
  author = {Rahman, Tarek and Hossen, Md Shaharia and Jannat, Miftahul and Jishan, Md. Rahadul Islam and Rahman, Md. Musfiqur and Rahman, Md. Mahbubur and Biswas, Susmita and Islam, Sadia and Mukta, Jannatun Noor},
  note   = {Manuscript; details to be updated}
}
```

- **Dataset license:** CC BY 4.0.
- **Code license:** not yet specified. Add a `LICENSE` file (for example MIT or Apache-2.0) before reuse; the code builds on [Ultralytics](https://github.com/ultralytics/ultralytics), which is released under AGPL-3.0, so check the implications for redistribution.
- **Contact:** Tarek Rahman (corresponding author), United International University, Dhaka.
