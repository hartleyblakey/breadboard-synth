from random import Random
from pathlib import Path

import argparse
import OpenImageIO as oiio

from functools import partial

import numpy as np

import json
from pydantic import TypeAdapter
from label_schema import SceneLabel, SCHEMA_VERSION

import os

from concurrent.futures import ProcessPoolExecutor

_pydantic_adapter = TypeAdapter(SceneLabel)

def load_label(path: Path) -> SceneLabel:
    raw = json.loads(path.read_text())
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema version was {raw.get('schema_version')}, expected {SCHEMA_VERSION}")
    return _pydantic_adapter.validate_python(raw)

def write_resistor_labels_yolo(scene_label: SceneLabel, path):

    labels = []

    for c in scene_label.components:

        if c.component_type != "resistor":
            continue
            
        component_type = scene_label.component_types[c.component_type]

        box = c.aabb

        vis_raw = np.array(c.keypoints.vis)

        vis = (vis_raw > 0.5).astype(int) + 1

        l = []
        l.append(0)
        l.append(box[0])
        l.append(box[1])
        l.append(box[2])
        l.append(box[3])
        for i, n in enumerate(c.keypoints.label):
            if n in component_type.pin_keypoints:
                l.append(c.keypoints.screen[i][0])
                l.append(c.keypoints.screen[i][1])
                l.append(vis[i])
        labels.append(l)

    labels = np.array(labels)

    kp_fmt = ["%.6f"] * len(scene_label.component_types["resistor"].pin_keypoints) + ["%d"]

    fmt = ["%d"] + ["%.6f"] * 4 + kp_fmt * ((labels.shape[1] - 5) // len(kp_fmt))
    np.savetxt(path, labels, fmt=fmt, newline='\n', delimiter=' ')


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".exr"}

def index_images(directory: Path) -> dict[str, Path]:
    """Map stem -> path for every image in the directory."""
    return {
        p.stem: p
        for p in directory.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    }

def read_image(filepath, format=None, chbegin=0, chend=None, subimage=None) -> np.ndarray:
    inp = oiio.ImageInput.open(str(filepath))
    if inp is None:
        raise IOError(oiio.geterror())
    spec = inp.spec()

    if chend is None:
        chend = spec.nchannels

    if format is None:
        format = spec.format

    if subimage is not None:
        miplevel = 0
        arr = inp.read_image(subimage, miplevel, chbegin, chend, format)
    else:
        arr = inp.read_image(chbegin, chend, format)

    return arr

def write_image(pixels: np.ndarray, filepath, format=None):
    buf = oiio.ImageBuf(pixels)
    buf.write(str(filepath))

def convert_one(p: Path, render_index: dict[str, Path], output: Path, val_fraction: float):

    label = load_label(p)

    rng = Random(p.stem)

    is_val = rng.random() < val_fraction

    split = "val" if is_val else "train"

    out_label = output / split / "labels" / (p.stem + ".txt")

    write_resistor_labels_yolo(label, out_label)

    in_rendered = render_index[p.stem]
    rendered = read_image(in_rendered)

    out_rendered = output / split / "images" / (p.stem + ".jpg")
    write_image(rendered, out_rendered)

    return 0

def main():
    parser = argparse.ArgumentParser(description="Convert raw json dump labels to a YOLO format for 2 point resistor labels")

    parser.add_argument("-i", "--input", type=Path, required=True, help="The top level run directory with raw json and image dump labels")
    parser.add_argument("-o", "--output", type=Path, required=True, help="The output yolo directory. Overwrites existing files but does not clear an existing directory")
    parser.add_argument("-f", "--val-fraction", type=float, default=0, help="The fraction of samples to sort into the val set")

    args = parser.parse_args()

    input: Path = args.input
    
    output: Path = args.output

    output.mkdir(parents=True, exist_ok=True)
    
    for split in ["train", "val"]:
        for sector in ["images", "labels"]:
            (output / split / sector).mkdir(parents=True, exist_ok=True)

    paths = list((input / "labels").iterdir())

    render_index = index_images(input / "images" / "rendered")

    print(f"Converting {len(paths)} labels...")
    
    num_milestones = 100

    milestones = np.round(np.linspace(0, len(paths) - 1, num_milestones)).astype(int)

    work = partial(convert_one, render_index=render_index, output=output, val_fraction = args.val_fraction)

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        for i, result in enumerate(executor.map(work, paths)):
            if i in milestones:
                fac = i / len(paths)
                print (f"{i} / {len(paths)}: {fac * 100:.1f}%")

    print("ok")

if __name__ == "__main__":
    main()