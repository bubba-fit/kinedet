# Third-Party Notices

This project and its released weights are licensed under the **Apache License 2.0**.
It builds upon the following permissive open-source works:

1. **YOLOX** (Megvii Inc.)
   - Source: https://github.com/Megvii-BaseDetection/YOLOX
   - Pinned revision: `6ddff4824372906469a7fae2dc3206c7aa4bbaee`
   - Base checkpoint: `yolox_tiny.pth` (`v0.1.1rc0`, SHA-256 `9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0`)
   - License: Apache-2.0

2. **OWLv2** (`google/owlv2-base-patch16-ensemble`, Google Research)
   - Used strictly offline as a teacher / auto-labeling assistant during data curation.
   - Pinned revision: `cfd3195ba4ea9592eec887ded089f4c08eff231d`
   - License: Apache-2.0

3. **Open Images Dataset V7** (Google LLC)
   - Only photographs explicitly recorded under **CC BY 2.0** were used during training curation (zero NC/ND images).
   - No raw training or evaluation images are redistributed in this repository.
   - License: CC BY 2.0 / CC BY 4.0 (annotations)

4. **Blender Cycles** (Blender Foundation)
   - Used offline to generate original procedural synthetic gym scenes (no Blender binaries or GPL code are linked or redistributed).
