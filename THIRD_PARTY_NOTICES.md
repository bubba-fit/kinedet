# Third-Party Notices & Attributions

KineDet (`KD`) source code and released weights are provided by Bubba Fit under the [Apache License 2.0](LICENSE). Nothing in this document constitutes legal advice; downstream users are responsible for reviewing upstream terms for their own use cases.

## Upstream Software & Pretrained Models

1. **YOLOX** — Copyright (c) Megvii Inc. All rights reserved.
   - Repository: https://github.com/Megvii-BaseDetection/YOLOX (Apache License 2.0)
   - Pinned revision: `6ddff4824372906469a7fae2dc3206c7aa4bbaee`
   - Base checkpoint: `yolox_tiny.pth` from release [`0.1.1rc0`](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) (SHA-256 `9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0`).
   - **Pretraining disclosure:** `yolox_tiny.pth` was pretrained by Megvii on MS COCO. COCO annotations are licensed under CC BY 4.0 while individual COCO images remain subject to their respective owners' terms (https://cocodataset.org/#termsofuse). Megvii's repository is licensed under Apache-2.0, though release assets do not carry a separate checkpoint-level license file; downstream users should perform their own compliance determination.

2. **OWLv2 (`google/owlv2-base-patch16-ensemble`)** — Google Research
   - Repository: https://huggingface.co/google/owlv2-base-patch16-ensemble
   - Pinned revision: `cfd3195ba4ea9592eec887ded089f4c08eff231d`
   - License: Apache License 2.0
   - Used strictly offline as a teacher/auto-labeling assistant during training curation and as a benchmark baseline. No OWLv2 code or weights are redistributed here.

3. **Blender Cycles** — Blender Foundation
   - Website: https://www.blender.org/ (GNU GPL v3.0)
   - Used offline to render procedural synthetic gym scenes. No Blender binaries or Blender source code are linked or redistributed.
   - `scripts/generate_synthetic_blender.py` is distributed by Bubba Fit under Apache-2.0 and imports Blender's `bpy` / `bmesh` Python API at runtime inside Blender; users executing or redistributing scripts that call `bpy` should review Blender's published Python API licensing FAQ (https://www.blender.org/support/faq/). Rendered image outputs are not covered by the GPL.

## Training Data Attribution

4. **Open Images Dataset V7** — Google LLC
   - Website: https://storage.googleapis.com/openimages/web/factsfigures_v7.html
   - Only photographs individually recorded under **CC BY 2.0** (https://creativecommons.org/licenses/by/2.0/) were selected during training curation (zero NC/ND licenses).
   - Full verifiable manifest of all 528 selected photographs (402 unique contributors, ImageIDs, photographer names, Flickr URLs, and SHA-256 hashes): [`data/openimages_v7_ccby2_manifest.csv`](data/openimages_v7_ccby2_manifest.csv).
   - No raw training photographs are redistributed in this repository.

## Showcase Gallery Photo Attributions (`assets/demo-openimages-grid.png`)

The six unseen real-world photographs displayed in `assets/demo-openimages-grid.png` were excluded from KineDet training and are reproduced under **CC BY 2.0** (https://creativecommons.org/licenses/by/2.0/) with KineDet bounding-box overlays and captions added:

| Open Images V7 ID | Photographer | Source URL | License | Modifications |
|---|---|---|---|---|
| `063f2bd7214d6b24` | brett jordan | https://www.flickr.com/photos/x1brett/14309037590 | CC BY 2.0 | Resized; KineDet detection boxes & caption added |
| `5375587728386fe8` | OC Always | https://www.flickr.com/photos/ocalways/15758460214 | CC BY 2.0 | Resized; KineDet detection boxes & caption added |
| `4e5afe29b14a55e9` | Keith McDuffee | https://www.flickr.com/photos/gudlyf/9514663341 | CC BY 2.0 | Resized; KineDet detection boxes & caption added |
| `445c5a30b28b6240` | slgckgc | https://www.flickr.com/photos/slgc/5442846299 | CC BY 2.0 | Resized; KineDet detection boxes & caption added |
| `16c97917e3a4a35f` | BCC Leisure Centres | https://www.flickr.com/photos/92902289@N06/8443758207/ | CC BY 2.0 | Resized; KineDet detection boxes & caption added |
| `138605b4b2d1a497` | David Wood | https://www.flickr.com/photos/24708362@N00/15681733984 | CC BY 2.0 | Resized; caption added (zero detections) |
