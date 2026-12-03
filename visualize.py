from functools import lru_cache
from random import Random
from pathlib import Path

import argparse
import OpenImageIO as oiio

import numpy as np

import json
from pydantic import TypeAdapter
from label_schema import SceneLabel, SCHEMA_VERSION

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

def write_image(pixels: np.ndarray, filepath, format=None):
    buf = oiio.ImageBuf(pixels)
    buf.write(str(filepath))

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".exr"}
def index_images(directory: Path) -> dict[str, Path]:
    """Map stem -> path for every image in the directory."""

    if not directory.exists():
        return {}

    return {
        p.stem: p
        for p in directory.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    }

def get_paths_index(directory: Path) -> dict[str, dict[str, Path]]:
    return {
        p: index_images(directory / p) for p in ["rendered", "normal", "depth", "masks"]
    }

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
        "id",
        "multi",
    ] + ["none"] * 10

    if not (input / "images" / "normal").exists():
        vis_names.remove("normal")
    
    if not (input / "images" / "depth").exists():
        vis_names.remove("depth")


    paths_index = get_paths_index(input / "images")

    @lru_cache(maxsize=20)
    def compute_image(vis, idx):
        label: SceneLabel = load_label(paths[idx])

        n = paths[idx].stem

        res = np.array([label.width, label.height])

        rng = Random(n)

        zeros = np.zeros((label.height, label.width, 4))

        if vis == "render":
            return read_image(paths_index["rendered"][n])[..., :3]
        elif vis == "normal":
            if paths_index["normal"].get(n) is None:
                return zeros[..., :3]
            return read_image(paths_index["normal"][n])[..., :3]
        elif vis == "depth":
            if paths_index["depth"].get(n) is None:
                return zeros[..., :3]

            depth = read_image(paths_index["depth"][n])[:, :, 0]

            depth -= np.min(depth)

            maxval = np.max(depth)

            if maxval > 0:
                depth /= maxval

            depth8 = (depth * 255).astype(np.uint8)
            
            return cv2.applyColorMap(depth8, cv2.COLORMAP_MAGMA)[..., ::-1]
        elif vis == "pose":
            base = read_image(paths_index["rendered"][n])[..., :3]
            base = np.ascontiguousarray(base)
            print(base.shape)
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
            base = read_image(paths_index["rendered"][n])[..., :3]
            anotated = base.astype(float).copy() / 1024.0
            with np.load(input / "images" / "amodal_masks" / f"{n}.npz") as data:
                masks = data["masks"]

                masks3 = np.stack([masks, masks, masks], axis=-1)

                for j, m in enumerate(masks3):
                    color = np.array([rng.random(), rng.random(), rng.random()])
                    color /= np.linalg.norm(color)
                    anotated += color * m 

            return anotated * (5 / len(masks))
        elif vis == "id":
            base = read_image(paths_index["rendered"][n])[..., :3]
            ids = read_image(paths_index["masks"][n]).astype(int)[:, :, 0]

            vecs = [np.array([rng.random(), rng.random(), rng.random()]) for _ in range(512)]
            colors = vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)

            return base.astype(float) / 1024 + colors[ids % len(colors)]
        elif vis == "multi":
            base = compute_image("pose", idx)

            stack = [
                compute_image("depth", idx),
                compute_image("normal", idx),
                compute_image("amodal", idx) * 255,
                compute_image("id", idx) * 255
            ]

            o = np.array([res[0] // 2, res[1] // 2]).astype(int)

            resized = [img[o[1]:o[1]+res[1]//4, o[0]: o[0] + res[0] // 4] for img in stack]

            clamped = [np.clip(img, 0, 255) for img in resized]
            
            return np.vstack([base, np.hstack(clamped)]).astype(np.uint8)
        else:
            return np.zeros((label.height, label.width, 3))


    annotated = compute_image(vis_names[sel], i)

    changed = False

    winname = "visualized: q:quit - s:save - " + "".join([f" {i}:{n} -" for i, n in enumerate(vis_names) if n != "none"])

    cv2.namedWindow(winname, cv2.WINDOW_NORMAL)

    while True:

        if changed:
            annotated = compute_image(vis_names[sel], i)
            changed = False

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
        if inp == ord('s'):
            write_image(annotated, f"{paths[i].stem}-{vis_names[sel]}.jpg")
        if inp == ord('q'):
            break
        
        cv2.imshow(winname, annotated[..., :3][..., ::-1])


    print("ok")

if __name__ == "__main__":
    main()