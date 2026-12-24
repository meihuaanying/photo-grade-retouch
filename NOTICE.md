# Third-Party Notices & Model License Notes

This repository (`photo-grade-retouch`) is licensed under the **MIT License** (see `LICENSE`).

The MIT license applies **only** to the original source code, scripts, tests, and documentation authored in this repository. **No model weights are redistributed inside this Git repository.** Model files are downloaded on demand by the user running `scripts/prepare_models.py` (or supplied by the user's own local environment), and each downloaded model remains governed by its own upstream license terms.

## 1. Google MediaPipe Models (Apache License 2.0)

Downloaded from `https://storage.googleapis.com/mediapipe-models/` (official MediaPipe model hosting):

- `face_landmarker.task` — MediaPipe Face Landmarker
- `pose_landmarker_lite.task` — MediaPipe Pose Landmarker (Lite)
- `selfie_multiclass_256x256.tflite` — MediaPipe Selfie Multiclass Segmenter
- `hair_segmenter.tflite` — MediaPipe Hair Segmenter

These models are published by Google under the **Apache License, Version 2.0**. The Python `mediapipe` package installed via pip is likewise Apache-2.0.

Official public test images used only by optional self-test helpers (`scripts/test_fixtures.py` / `model_manifest.py`, downloaded on demand to a local cache when running self-tests — never committed to this repository) originate from the `google-ai-edge/mediapipe` public test-data repository (Apache-2.0; individual upstream photograph rights, e.g. public-domain U.S. government portrait or MediaPipe sample photos, remain with their respective sources). **No personal/private photographs of the authors or users are included in this repository.**

## 2. GroundingDINO (Apache License 2.0)

- Hugging Face repository: `IDEA-Research/grounding-dino-tiny` (pinned commit recorded in `scripts/model_manifest.py`)
- Upstream project: IDEA-Research GroundingDINO
- License: **Apache License 2.0**

## 3. SAM 2.1 (Meta)

- Hugging Face repository: `facebook/sam2.1-hiera-base-plus` (pinned commit recorded in `scripts/model_manifest.py`)
- Upstream project: Meta Segment Anything Model 2 (`facebookresearch/sam2`)
- License: Please refer to the `LICENSE` file shipped in the upstream `facebook/sam2.1-hiera-base-plus` model repository and `facebookresearch/sam2` repository for the exact terms applicable to code and weights (SAM 2 is distributed under Meta's open SAM 2 terms). Users are responsible for reviewing and complying with those terms before use.

## 4. Big-LaMa (`big-lama.pt`) — Commercial Use Caution

- File: `big-lama.pt` (~205 MB TorchScript checkpoint)
- Default download source: `https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt` (Sanster's IOPaint / lama-cleaner model distribution of the LaMa model; fallback mirrors recorded in `scripts/model_manifest.py`).
- Upstream LaMa project (`advimman/lama`): source code is licensed under **Apache License 2.0**.
- **Important dataset / weight caveat**: LaMa models are trained on the **Places2** dataset. Places2's dataset terms state non-commercial / academic research usage conditions. Redistributed pretrained weights may therefore carry dataset-derived usage restrictions even where model code is Apache-2.0.
  **Before using background object removal on commercial client deliverables (paid portraits, commercial advertising, resale), you must independently review Places2 / LaMa checkpoint terms, obtain any required permission, or substitute an inpainting model whose weights carry an explicit commercial license.**

## 5. Meta Sapiens / Sapiens2 (Research Only — Disabled in Production Gates)

This repository contains optional research hooks/references discussing Sapiens2 surface-normal or human parsing evaluation. Sapiens weights are **not** downloaded by default `prepare_models.py` targets and **strict v2 production workflow JSON forbids `allow_restricted_research` and underscore-prefixed internal keys** (`validate_retouch_overrides` rejects them). Meta's Sapiens family licenses include research-use restrictions; do not enable restricted research checkpoints in production or commercial workflows without appropriate Meta licensing.

## 6. Optional External Software

Users may configure paths to their own licensed installations of Adobe Photoshop, Adobe Lightroom Classic, darktable (GPLv3, invoked as external CLI only, not linked into MIT code), ExifTool (Artistic License / GPL dual license for Perl core, invoked as external CLI via `metadata_engine.py`), or ComfyUI (GPLv3, external process). These external programs are **not** bundled or distributed by this repository; their respective licenses apply to their own installations.
