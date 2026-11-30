import bpy
import os
import sys
from pathlib import Path

import argparse

#  blender -b synthetic_bb.blend -P render.py -- --n 1000 --start 2091 -o ./output/run0

REPO = os.path.dirname(bpy.data.filepath)   # the folder with the .blend 
if REPO not in sys.path:
    sys.path.append(REPO)

import randomize

from time import perf_counter

def render_n_samples(n, output_dir: Path = REPO):
    output_dir.mkdir(parents=True,exist_ok=True)
    start_time = perf_counter()

    for i in range(n):
        current_frame = bpy.context.scene.synth_data_seed

        print(f"Starting frame {current_frame}...")

        components, labels_world, meta = randomize.randomize_scene(current_frame)
        
        randomize.export_sample(bpy.context.scene, components, labels_world, meta, output_dir, current_frame)
        seconds = (perf_counter() - start_time) / (i + 1) * n
        remaining = seconds * (1 - (i / n))
        print(f"Rendered frame {i+1}/{n}. ETA {seconds / 60 / 60:0.3f} hours, {remaining / 60 / 60:0.3f} remaining")
        
        bpy.context.scene.synth_data_seed += 1
        bpy.ops.outliner.orphans_purge(do_recursive=True)
        
    print(f"Finished rendering {n} frames")


parser = argparse.ArgumentParser(description="Render n scenes with sequential seeds from an initial starting point")

parser.add_argument("--n", type=int, help="The number of scenes to render")
parser.add_argument("--start", type=int, default=0, help="The first seed to render")
parser.add_argument("-o", "--output-dir", type=Path, default=REPO, help="The output directory")
# parser.add_argument("-a", "--auto", action="store_true", help="Choose seed based on existing files")


if "--" in sys.argv:
    # Arguments passed after '--' are intended for the script instead of blender
    # https://docs.blender.org/manual/en/latest/advanced/command_line/arguments.html#
    script_args = sys.argv[sys.argv.index("--") + 1 :]
else:
    script_args = []

args = parser.parse_args(script_args)


bpy.types.Scene.synth_data_seed = bpy.props.IntProperty(
    name="Seed",
    description="The image index and seed used to generate the content of the scene",
    default=0,
    min=0,
    max=0xFFFFFF
)

bpy.context.scene.synth_data_seed = args.start

render_n_samples(args.n, args.output_dir)