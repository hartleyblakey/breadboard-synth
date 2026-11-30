# Crude synthetic breadboards in blender

## Overview

Procedurally generate breadboards with randomly placed components, randomly lit and on a random background texture.

There are 4 components: Resistors, LEDs, jumper wires, and the Metro Mini microcontroller.

All are crudely modeled and unrealistic. Instead, lots of randomization was applied to hopefully allow for some level of transfer from synthetic images to real ones.

Generates amodal masks and id masks as well as pose labels for the pin positions of each component. Normal and depth textures are also saved alongside the other labels.

Labels are in a custom format described partially by `label_schema.py` and require conversion before training.

Currently, only a converter for single class resistor pose labels in the YOLO format exists.

## Label Structure

TODO

## Setup:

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

Use [q] to quit, [a, d] to cycle through the images, and [1-6] to choose the debug view


## Non-Exaustive Issue List

### Performance

The generation code, scene complexity, and EEVEE render settings were optimized for a ~5-10k image overnight render on an rx9070 GPU. Less powerful systems may crash or take longer to generate images. The only other systems tested were an rtx3050ti laptop on windows which took over a minute per image, and the laptops 680m integrated gpu which crashed.

### (Non)Reproducibility

The results might be roughly reproducable run-to-run on the same machine with the same blender version, but there will be differences between machines as small changes have a cascading effect.

