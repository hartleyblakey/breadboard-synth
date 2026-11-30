from random import Random
from pathlib import Path

import argparse
import OpenImageIO as oiio

import numpy as np

import json
from pydantic import TypeAdapter
from label_schema import SceneLabel, SCHEMA_VERSION

import os

import cv2

_pydantic_adapter = TypeAdapter(SceneLabel)

def load_label(path: Path) -> SceneLabel:
    raw = json.loads(path.read_text())
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema version was {raw.get('schema_version')}, expected {SCHEMA_VERSION}")
    return _pydantic_adapter.validate_python(raw)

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

def main():
    parser = argparse.ArgumentParser(description="Convert raw json dump labels to a YOLO format for 2 point resistor labels")

    parser.add_argument("-i", "--input", type=Path, required=True, help="The top level run directory with raw json and image dump labels")

    args = parser.parse_args()

    input: Path = args.input

    paths = list((input / "labels").iterdir())

    i = 0
    sel = 1

    vis_names = [
        "none",
        "pose",
        "render",
        "normal",
        "depth",
        "amodal",
        "id"
    ] + ["none"] * 10

    def get_image():
        label: SceneLabel = load_label(paths[i])

        vis = vis_names[sel]

        n = paths[i].stem
        res = np.array([label.width, label.height])

        rng = Random(n)

        if vis == "render":
            return read_image(input / "images" / "rendered" / f"{n}.png")
        elif vis == "normal":
            return read_image(input / "images" / "normal" / f"{n}.png")
        elif vis == "depth":
            depth = read_image(input / "images" / "depth" / f"{n}.exr")[:, :, 0]

            depth -= np.min(depth)
            depth /= np.max(depth)

            depth8 = (depth * 255).astype(np.uint8)
            
            return cv2.applyColorMap(depth8, cv2.COLORMAP_MAGMA)[..., ::-1]
        elif vis == "pose":
            base = read_image(input / "images" / "rendered" / f"{n}.png")

            for _, l in label.keypoints["breadboard"]["screen"].items():
                pt = np.array(l)[:2] * res
                cv2.circle(base, pt.astype(int), 5, [128, 255, 128], -1)

            for c in label.components:
                kpts = np.array(c.keypoints.screen)
                vis = np.array(c.keypoints.vis)

                good_color = np.array([0.1, 1.0, 0.5])
                bad_color = np.array([1.0, 0.4, 0.2])

                ct = label.component_types[c.component_type]

                for j in range(kpts.shape[0]):
                    filled = c.keypoints.label[j] in ct.pin_keypoints
                    color = (good_color * vis[j] + bad_color * (1 - vis[j])) * 255
                    pts = kpts[j][:2] * res
                    cv2.circle(base, pts.astype(int), 4, color, -1 if filled else 1)
                
                b_c = np.array([c.aabb[0], c.aabb[1]])
                b_e = np.array([c.aabb[2], c.aabb[3]])

                small = ((b_c - b_e * 0.5) * res).astype(int)
                large = ((b_c + b_e * 0.5) * res).astype(int)
                cv2.rectangle(base, small, large, [155, 215, 255], 1)

            return base
        elif vis == "amodal":
            base = read_image(input / "images" / "rendered" / f"{n}.png")[..., :3].astype(float) / 1024
            anotated = base.copy()
            with np.load(input / "images" / "amodal_masks" / f"{n}.npz") as data:
                masks = data["masks"]

                masks3 = np.stack([masks, masks, masks], axis=-1)

                for j, m in enumerate(masks3):
                    color = np.array([rng.random(), rng.random(), rng.random()])
                    color /= np.linalg.norm(color)
                    anotated += color * m 

            return anotated * (5 / len(masks))
        elif vis == "id":
            base = read_image(input / "images" / "rendered" / f"{n}.png")[..., :3].astype(float) / 1024
            ids = read_image(input / "images" / "masks" / f"{n}.png").astype(int)[:, :, 0]

            vecs = [np.array([rng.random(), rng.random(), rng.random()]) for _ in range(512)]
            colors = vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)

            return base + colors[ids % len(colors)]
        else:
            return np.zeros((label.height, label.width, 3))

    annotated = get_image()

    changed = False

    while True:

        if changed:
            annotated = get_image()

        inp = cv2.waitKey(16)
        if inp == ord('a'):
            i = i - 1 if i > 0 else len(paths) - 1
            changed = True
        if inp == ord('d'):
            i = i + 1 if i < len(paths) - 1 else 0
            changed = True
        if inp >= ord('0') and inp <= ord('9'):
            sel = inp - ord('0')
            changed = True
        if inp == ord('q'):
            break
        
        cv2.imshow("visualized: q:quit -" + "".join([f" {i}:{n} -" for i, n in enumerate(vis_names) if n != "none"]), annotated[..., :3][..., ::-1])


    print("ok")

if __name__ == "__main__":
    main()