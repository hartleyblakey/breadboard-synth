# Crude synthetic breadboards in blender

![An example of the synthetic data showing pose, geometry, and mask outputs](breadboard_v1_00013-multi.jpg)

## Overview

Renders images of breadboards with random components, lighting, and background textures.

Probably not really extensible or worth fixing, a dataset of 5k raw dumped labels can be found at [raw drive link] (53GB), without geometry at [no geom drive link] (17GB), and the corresponding YOLO resistor pose conversions at [resistor pose drive link] (2.5GB)

There are 4 components: Resistors, LEDs, jumper wires, and the Metro Mini microcontroller.

All are crudely modeled and unrealistic. Instead, lots of randomization was applied to hopefully allow for some level of transfer from synthetic images to real ones.

Generates amodal masks and id masks as well as pose labels for the pin positions of each component. Normal and depth textures are also saved alongside the other labels.

Labels are in a custom format described partially by `label_schema.py` and require conversion before training.

Currently, only a converter for single class resistor pose labels in the YOLO format exists in the form of `convert_resistor_yolo.py`.

## Setup

### 1. Install Blender 5.3

Note: the blender cli executable is required later

https://download.blender.org

Or go to the 5.3 download files directly: https://download.blender.org/release/Blender5.3


### 2. Download the python dependencies for outside setup and tools

`uv` is required for everything outside blender: https://docs.astral.sh/uv/getting-started/installation/

Then:
```bash
cd breadboard-synth
uv sync
```


### 3. Download the externally hosted textures

```bash
uv run load_polyhaven_resources.py
```

This is a very simple script and not parallelized in any way. It takes a long time and downloads about 1.8GB of files.


### 4. Render images

Render 5 test images, starting from seed 0 and ending at seed 4:

```bash
blender -b synthetic_bb.blend -P render.py -- --n 5 --start 0 -o ./output/run0
```

### 5. (Optional) Visually confirm the labels

```bash
uv run visualize.py -i ./output/run0
```

Use [q] to quit, [a, d] to cycle through the images, and [1-7] to choose the debug view

The window title lists the valid debug views. 

You can press [s] to save the image as a jpeg to your current directory.


## Label Structure


The generated dumped labels are stored in parallel directories with matching filenames. So `breadboard_v1_00013.json` under `labels/` goes with `breadboard_v1_00013.png` under `images/rendered/`


### Text data:

Pose labels and scene metadata are stored under `labels/name.json`, and can be loaded into an instance of the SceneLabel dataclass from label_schema.py with:

```python
import json
from label_schema import SceneLabel
from pydantic import TypeAdapter
_pydantic_adapter = TypeAdapter(SceneLabel)
raw = json.loads(path.read_text())
label = _pydantic_adapter.validate_python(raw)
```
### Image data:

- rendered
    - `images/rendered/name.png`: The rendered image
- masks
    - `images/masks/name.png`: 16bit grayscale PNG of integer instance IDs. 
    - The matching instance id of a component label can be found with `label.instance_id_manifest[component_label.instance_name]`, where `component_label` is an Instance of ComponentLabel under `label.components`.
- amodal masks
    - `images/amodal_masks/name.npz`: compressed numpy npz containing ndarray `amodal_masks` of shape (n, h, w)
    - The first axis corresponds to the components in label.components. So n == len(label.components)
    - Values are floats from 0...1 and contain an image-sized antialiased mask of the component at that index
- normals
    - `images/normal/name.png`: 16bit rgb png `normal * 0.5 + 0.5`
    - normals are in world space
- depth
    - `images/depth/name.exr`: 32bit float exr, view space -z
    - Not normalized
    - Could be converted to world space distance using the view and projection matrices under `label.meta["camera"]["camera_view"]` and `label.meta["camera"]["camera_proj"]`


## Non-Exhaustive Issue List

### Implementation

- The generation of the resistor and jumper wire meshes is handled by tangled and confusing geometry node graphs configured through the blender UI
- Everything about the breadboard is hardcoded and often mislabled. Notably, the pin holes do not match up 100% correctly with the texture, and the pin labels are misleading (base_top is on the bottom, the integer column labels are inverted, etc)
- 3 slightly different functions to convert world to screen space, some of which flip the y axis for ML convention and some don't
- Too much structure for a hacky prototype and not nearly enough for a real project

### Realism

The generated models, lighting, background textures, and camera simulation are nothing like the target domain of mobile or chromebook webcam images of specific kits with minor mistakes.

The scenes also lack distractors.

### Performance and Stability

The generation code, scene complexity, and EEVEE render settings were optimized for a ~5-10k image overnight render on an rx9070 GPU. Less powerful systems may crash or take longer to generate images. The only other systems tested were an rtx3050ti laptop on windows which took over a minute per image, and the laptops 680m integrated gpu which crashed.

### (Non)Reproducibility

The results might be roughly reproducible run-to-run on the same machine with the same blender version, but there will be differences between machines as small changes have a cascading effect.

## Future Work

Rewrite with AI