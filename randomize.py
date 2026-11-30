from platform import platform
import label_schema
from label_schema import SceneLabel, ComponentLabel, KeypointLabels, ComponentTypeLabel
from typing import Any
from util import get_git_commit_hash, get_git_dirty
from util import read_cryptomatte_manifest
from util import read_image, write_image, read_multilayer_exr_subimages
from component import bb_local_to_world, BB_LOCAL_TO_WORLD, BB_WORLD_TO_LOCAL
from component import ComponentType
from scene_config import ALL_COMPONENTS, ALL_COMPONENTS_LIST
from scene_config import PLACEMENT_CONFIG_TABLE
from component import set_input
from scene_config import PLACEMENT_CONFIGS
from component import ComponentInstance
from debug import timer_start, timer_end
import scene_config
from board import UNIFORM_WEIGHTS
from board import PINS, LABELS, TOTAL_PINS, BB_SIZE_METERS, BB_NAME

import OpenImageIO as oiio

from enum import Enum
import json
import os
from math import pi
from pathlib import Path
from random import Random

import bpy
import bpy_extras
import numpy as np
from mathutils import Vector, Matrix, Quaternion

SCRIPT_DIR = Path(__file__).resolve().parent

PROFILE_GENERATION = False

hdri_names = list((SCRIPT_DIR / "resources" / "polyhaven" / "hdris").glob("*/*.hdr")) 
texture_dirs = list((SCRIPT_DIR / "resources" / "polyhaven" / "textures").iterdir())

BASE_COMPOSITOR_NAME = "meta_file_output"
AMODAL_COMPOSITOR_NAME = "meta_amodal_file_output"

TEMP_DIR = Path(bpy.app.tempdir)
RENDER_DIR = TEMP_DIR / "synth_render"

FILE_OUTPUT_PREFIX = "synth_meta_"

# Temporary images saved by file output nodes in the compositor. All are EXR for precision and convenience.
#
# Extra output files need to be kept in sync with the compositor node tree in the blender UI.
#
# The input name needs to match the file stem here, unless it is multilayer in which case the
# input name does not effect the generated filepath
#
# The "file name" prefix is overwritten to be FILE_OUTPUT_PREFIX and the directory to RENDER_DIR
# in `init_compositor()`

class FileOutputRef(Enum):
    CRYPTOMATTE = ("cryptomatte", BASE_COMPOSITOR_NAME, "File Output Cryptomatte", True)
    NORMAL = ("normal", BASE_COMPOSITOR_NAME, "File Output Normal")
    WORLD = ("world", BASE_COMPOSITOR_NAME, "File Output World")
    DEPTH = ("depth", BASE_COMPOSITOR_NAME, "File Output Depth")
    RENDER = ("render", BASE_COMPOSITOR_NAME, "File Output Render")
    KEYPOINT_MASK = ("keypoint_mask", BASE_COMPOSITOR_NAME, "File Output Keypoint Mask")  # unused
    AMODAL_WORLD = ("amodal_world", AMODAL_COMPOSITOR_NAME, "File Output Amodal World")

    def __init__(self, label: str, compositor_name: str, node_label: str, multilayer: bool = False):
        self.label = label
        self.compositor_name = compositor_name
        self.node_label = node_label
        self.multilayer = multilayer

    @property
    def path(self) -> Path:
        return RENDER_DIR / (FILE_OUTPUT_PREFIX + f"{self.label}.exr")


COMPONENTS: list[ComponentInstance] = []

CLASS_INDICES = {
    "resistor": 0,
    "led": 1,
    "jumper": 2,
    "metro-mini": 3,
}

COMPONENT_ID_OFFSET = 0xFF

STATIC_INSTANCE_IDS = {
    "Breadboard": 1,
    "Table": 2,
}

def instance_id_to_component_id(id):
    if id >= COMPONENT_ID_OFFSET:
        return id - COMPONENT_ID_OFFSET
    else:
        return None

def component_id_to_instance_id(id):
    return id + COMPONENT_ID_OFFSET


def init_compositor(scene: bpy.types.Scene):
    RENDER_DIR.mkdir(parents=True, exist_ok=True)

    scene.render.filepath = str(RENDER_DIR / "render_result") + scene.render.file_extension

    # file output nodes append the input label to the filename for single layer images
    # input names for multi-layer images are not checked
    # 
    # needed to make the file path python athoritative so the temp dir can be changed
    def update_node_in_group(node_group: bpy.types.NodeGroup, output_ref: FileOutputRef ):
        node: bpy.types.Node | None = next((n for n in node_group.nodes if n.label == output_ref.node_label), None)
        if node is None:
            raise RuntimeError(f"Expected to find node {output_ref.node_label} in the compositor node tree, but it does not exist")

        node.directory = str(RENDER_DIR)

        if output_ref.multilayer:
            node.file_name = output_ref.path.stem
        else:
            node.file_name = FILE_OUTPUT_PREFIX
            node.file_output_items[0].name = output_ref.label
            
    for output_ref in FileOutputRef:
        node_group = bpy.data.node_groups.get(output_ref.compositor_name)
        if node_group is None:
            raise RuntimeError(f"Expected to find compositor node group {output_ref.compositor_name}, but it does not exist")

        update_node_in_group(node_group, output_ref)

def clear_temporary_compositor_outputs(scene: bpy.types.Scene):
    for output_ref in FileOutputRef:
        if output_ref.compositor_name == scene.compositing_node_group.name:
            output_ref.path.unlink(missing_ok=True)

def init_breadboard():
    bb_obj = bpy.data.objects["Breadboard"]
    bb_obj.matrix_world = Matrix.LocRotScale([0,0,0], Quaternion(), [1,1,1])
    bb_obj.dimensions = BB_SIZE_METERS

    bb_corners_local = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [1, 0, 0],
        [1, 1, 0]
    ])

    bb_corners_world = bb_local_to_world(bb_corners_local)

    labels = {
        f"corner_{i}": c for i, c in enumerate(bb_corners_world)
    }

    meta = {
        "dim_world": BB_SIZE_METERS.tolist(),
        "object_to_world": np.asarray(bb_obj.matrix_world).tolist(),
        "pins_local": PINS.tolist(),
        "raw_labels": LABELS,
        "board_name": BB_NAME,
        "local_to_world": BB_LOCAL_TO_WORLD.tolist(),
        "world_to_local": BB_WORLD_TO_LOCAL.tolist(),
        "instance_id": STATIC_INSTANCE_IDS["Breadboard"],
        "texture_name": "830_pin_old_opaque_white_1",
    }

    return labels, meta

# Unused attempt to define keypoints in the blender UI with empty children and custom properties
def _add_empty_child(parent_obj: bpy.types.Object, pos: np.ndarray, scale: np.ndarray, index: int, kp_type: str = "pin", name: str = "kp"):
    base_obj = bpy.data.objects["KeyPoint"]
    
    kp_obj = base_obj.copy()
    kp_obj.data = kp_obj.data.copy()
    kp_obj.parent = parent_obj
    kp_obj.name = "kp"
    kp_obj["kp_name"] = name
    kp_obj["kp_index"] = index
    kp_obj["kp_type"] = kp_type
    for col in parent_obj.users_collection:
        col.objects.link(kp_obj)
    
    matrix_world = Matrix.LocRotScale(pos, None, scale)

    kp_obj.matrix_world = matrix_world

    return kp_obj

def _add_empty_children(components: list[ComponentInstance]):

    scales = {
        "resistor": np.array([0.05, 0.05, 0.175]),
        "jumper": np.array([0.2, 0.2, 0.4]),
        "led": np.array([0.125, 0.125, 0.75]),
        "metro-mini": np.array([0.07, 0.07, 0.2]),
    }

    for c in components:
        index = 0
        for i in range(len(c.keypoints_world)):
            pos = c.keypoints_world[i]
            scale = scales[c.ct.name]
            _add_empty_child(c.obj, pos, scale, index)
            index += 1
        for name, pos in c.labels_world.items():
            scale = np.array([0.25, 0.25, 0.25])
            _add_empty_child(c.obj, pos, scale, index, kp_type="aux", name=name)
            index += 1

def get_realized_bounding_box_gt(obj, depsgraph):
    
    obj_evaluated = obj.evaluated_get(depsgraph)
    mesh = obj_evaluated.to_mesh()
    matrix_world = obj_evaluated.matrix_world
    scene = bpy.context.scene
    camera = scene.camera
    coords_2d = []
    # print(f"evaluated object has {len(mesh.vertices)} vertices")
    for vertex in mesh.vertices:
        # Convert local vertex coordinates to 3D world space
        world_coord = matrix_world @ vertex.co
        # Project 3D world space to 2D camera View (NDC Space: 0.0 to 1.0)
        ndc_coord = bpy_extras.object_utils.world_to_camera_view(
            scene, camera, world_coord
        )
        coords_2d.append(ndc_coord)

    # Free memory
    obj_evaluated.to_mesh_clear()

    # 4. Calculate bounding box boundaries
    min_x = min(co.x for co in coords_2d)
    max_x = max(co.x for co in coords_2d)
    min_y = min(co.y for co in coords_2d)
    max_y = max(co.y for co in coords_2d)

    min_y_cv = 1.0 - max_y
    max_y_cv = 1.0 - min_y

    center_x = (min_x + max_x) / 2
    center_y = (min_y_cv + max_y_cv) / 2

    extent_x = max_x - min_x
    extent_y = max_y_cv - min_y_cv

    return [center_x, center_y, extent_x, extent_y]

def get_realized_aabb(obj, depsgraph) -> tuple[np.array, np.array]:
    
    obj_evaluated = obj.evaluated_get(depsgraph)
    mesh = obj_evaluated.to_mesh()
    obj_to_world = obj_evaluated.matrix_world
    scene = bpy.context.scene
    camera = scene.camera
    coords_2d = []
    # print(f"evaluated object has {len(mesh.vertices)} vertices")

    world_to_cam_np = np.array(camera.matrix_world.normalized().inverted())
    obj_to_world_np = np.array(obj_to_world)

    obj_to_cam_np = world_to_cam_np @ obj_to_world_np

    # copied from the source for world_to_camera_view
    # https://projects.blender.org/blender/blender/src/branch/main/scripts/modules/bpy_extras/object_utils.py

    # vertices = np.array([v.co for v in mesh.vertices])
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    vertices = co.reshape(-1, 3)

    # (x, y, z) to (x, y, z, 1)
    vertices_pad = np.concatenate([vertices, np.ones((len(vertices), 1))], axis=1)


    co_local = (obj_to_cam_np @ vertices_pad.T).T[:, :3]

    # points on frustom plane in local camera object space
    frame = np.array([v for v in camera.data.view_frame(scene=scene)[:3]])
    
    frame_proj = frame[:, :2] / -frame[:, 2:3]

    fmin = np.array([frame_proj[2, 0], frame_proj[1, 1]])
    fmax = np.array([frame_proj[1, 0], frame_proj[0, 1]])

    co_local_proj = co_local[:, :2] / -co_local[:, 2:3]

    # normalize to 0..1 inside the view frustum. Points outside the camera will be outside 0..1
    co_screen = (co_local_proj - fmin) / (fmax - fmin)

    obj_evaluated.to_mesh_clear()

    pmin = np.min(co_screen, axis=0)
    pmax = np.max(co_screen, axis=0)
    
    return pmin, pmax

def world_to_screen_2d(points):
    scene = bpy.context.scene
    camera = scene.camera

    world_to_cam_np = np.array(camera.matrix_world.normalized().inverted())

    # copied from the source for world_to_camera_view
    # https://projects.blender.org/blender/blender/src/branch/main/scripts/modules/bpy_extras/object_utils.py

    points = np.asarray(points)

    points = points.reshape(-1, 3)

    # (x, y, z) to (x, y, z, 1)
    points_pad = np.concatenate([points, np.ones((len(points), 1))], axis=1)

    co_local = (world_to_cam_np @ points_pad.T).T[:, :3]

    # points on frustom plane in local camera object space
    frame = np.array([v for v in camera.data.view_frame(scene=scene)[:3]])
    
    frame_proj = frame[:, :2] / -frame[:, 2:3]

    fmin = np.array([frame_proj[2, 0], frame_proj[1, 1]])
    fmax = np.array([frame_proj[1, 0], frame_proj[0, 1]])

    co_local_proj = co_local[:, :2] / -co_local[:, 2:3]

    # normalize to 0..1 inside the view frustum. Points outside the camera will be outside 0..1
    co_screen = (co_local_proj - fmin) / (fmax - fmin)
    
    co_screen[:, 1] = 1 - co_screen[:, 1]

    out_shape = points.shape[:-1] + (2,)

    return co_screen.reshape(out_shape)

def get_realized_bounding_box_yolo(obj, depsgraph):
    pmin, pmax = get_realized_aabb(obj, depsgraph)
    
    center = (pmin + pmax) / 2

    # convert from blender lower left 0,0 to YOLO upper left 0,0
    center[1] = 1.0 - center[1]

    extent = pmax - pmin

    return [center[0], center[1], extent[0], extent[1]]

def world_to_screen(points) -> np.ndarray:

    points_np = np.array(points)

    if points_np.size == 0:
        return points_np

    scene = bpy.context.scene
    camera = scene.camera
    points_flat: np.ndarray[tuple[int, int], np.dtype[Any]] = np.reshape(points_np, (-1, 3))
    result = np.array(
        [
            bpy_extras.object_utils.world_to_camera_view(scene, camera, Vector(p))
            for p in points_flat
        ]
    )

    result[:, 1] = 1.0 - result[:, 1]

    result = result.reshape(points_np.shape)

    return result

def check_visibility(pos):
    scene = bpy.context.scene
    camera = scene.camera

    pos = Vector(pos)
    ro = Vector(camera.location)
    rd = (pos - ro).normalized()
    result = scene.ray_cast(scene.view_layers[0].depsgraph, ro, rd)
    if result[0]:
        if np.linalg.norm(result[1] - pos) < 0.05:
            return 2
    return 1

def remove_component(c: ComponentInstance, occupied_pins: np.ndarray[bool]=None):
    bpy.data.objects.remove(c.obj, do_unlink=True)
    if occupied_pins is not None:
        for i in c.placement.occluded_indices:
            occupied_pins[i] = False    

def clean_generated_objects():
    COMPONENTS.clear()

    to_delete = [obj for obj in bpy.data.objects if "generated" in obj]

    for obj in to_delete:
        bpy.data.objects.remove(obj, do_unlink=True)

def randomize_scene(scene_index: int):
    seed = 42
    rng = Random((seed << 16) + scene_index)

    scene = bpy.context.scene

    if scene is None:
        raise RuntimeError("Error: No active scene found")

    init_compositor(scene)

    timer_start("randomize scene")

    clean_generated_objects()
    
    labels_world = {}
    meta = {}

    timer_start("init breadboard")
    labels_world["breadboard"], meta["breadboard"] = init_breadboard()
    timer_end()

    timer_start("position camera")
    labels_world["camera"], meta["camera"] = randomize_camera(rng, scene)
    timer_end()

    timer_start("randomize textures")
    hdri_path = hdri_names[rng.randint(0, len(hdri_names) - 1)]

    set_environment_map(
        scene,
        hdri_path,
        (
            0,
            0,
            rng.uniform(0, 2 * pi),
        ),
    )

    textures_path = rng.choice(texture_dirs)

    set_floor_texture(textures_path, (), (), ())

    meta["env"] = {"hdri_path": str(hdri_path)}
    meta["floor"] = {"textures_path": str(textures_path)}

    timer_end()

    occupied_pins = np.zeros((TOTAL_PINS,), dtype=bool)

    placement_failed = 0

    placement_weights = scene_config.scene_default_weights(rng)

    for comp_type in scene_config.ALL_COMPONENTS_LIST:
        for arg, val in comp_type.setup_scene(rng).items():
            bpy.context.view_layer[arg] = val

    for config in scene_config.PLACEMENT_CONFIGS:
        timer_start(config.name)
        weights = config.override_weights(rng) if config.override_weights is not None else placement_weights
        placement_failed += rejection_sample_class_objects(rng, ALL_COMPONENTS[config.name], occupied_pins, weights=weights)
        timer_end()

    if placement_failed > 0:
        print(f"{placement_failed} components failed to place")

    labels_world["lights"], meta["lights"] = generate_lights(rng)

    timer_end()

    return COMPONENTS, labels_world, meta

def get_all_keypoint_visibilities(rng: Random, components: list[ComponentInstance], amodal_masks: np.ndarray, masks: np.ndarray, amodal_world_pass: np.ndarray, world_pass: np.ndarray, depsgraph: bpy.types.Depsgraph = None, _show_debug_image = False) -> list[np.ndarray]:
    assert(len(masks) == len(components))

    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()

    h, w = masks.shape[1:3]

    res = np.array([w, h])

    all_vis = []
    if _show_debug_image:
        debug = np.zeros((h, w, 4), dtype=np.float32)
        debug += np.sum(masks, axis=0, dtype=np.float32)[..., None]
        debug /= np.array([4, 4, 4, 1])
        print(debug.shape)
    for i in range(len(components)):
        c = components[i]
        m = masks[i]
        am = amodal_masks[i]

        vis = np.zeros(len(c.labels_world.values()), dtype=float)

        label_index = {n:j for j, n in enumerate(c.ct.keypoint_names)}

        for n, p in c.labels_world.items():
            j = label_index[n]

            samples_world = np.array([rng.random() for _ in range(3000)]).reshape((-1, 3))

            quota = 32

            samples_world *= 2
            samples_world -= 1

            radii = np.array(c.ct.keypoint_radii[j])

            samples_world *= radii
            samples_world += p

            samples_screen = world_to_screen_2d(samples_world)

            samples_pixel = (samples_screen[:, :2] * res).astype(int)

            on_screen = np.all((samples_pixel >= 0) & (samples_pixel < res), axis=1)

            visible_samples_pixel = samples_pixel[on_screen]
            
            kp_offset: np.ndarray = world_pass[visible_samples_pixel[:, 1], visible_samples_pixel[:, 0], :3] - samples_world[on_screen]
            inside_keypoint = np.linalg.norm(kp_offset / radii, axis=1) < 1.0

            amodal_kp_offset: np.ndarray = amodal_world_pass[i, visible_samples_pixel[:, 1], visible_samples_pixel[:, 0], :3] - samples_world[on_screen]
            inside_amodal_keypoint = np.linalg.norm(amodal_kp_offset / radii, axis=1) < 1.0

            candidate = np.zeros((samples_pixel.shape[0]), dtype=bool)

            candidate[on_screen] = (am[visible_samples_pixel[:, 1], visible_samples_pixel[:, 0]] > 0.5) & inside_amodal_keypoint

            verified = np.zeros((samples_pixel.shape[0]), dtype=bool)

            verified[on_screen] = (m[visible_samples_pixel[:, 1], visible_samples_pixel[:, 0]] > 0.5) & inside_keypoint

            valid_idx = np.flatnonzero(candidate)
            
            if _show_debug_image:
                dc = np.array([rng.random() for _ in range(3)])

                debug[samples_pixel[valid_idx][:, 1], samples_pixel[valid_idx][:, 0]] = np.array([dc[0], dc[1], dc[2], 1]) * np.array([0.5, 0.5, 0.5, 1])

                verified_idx: np.ndarray[tuple[int], np.dtype[np.signedinteger[np._NBitIntP]]] = np.flatnonzero(verified)
                debug[samples_pixel[verified_idx][:, 1], samples_pixel[verified_idx][:, 0]] = np.array([dc[0], dc[1], dc[2], 1])

            total_samples = np.minimum(len(valid_idx), quota)

            verified_samples = 0

            for si in valid_idx[:quota]:
                if verified[si]:
                    verified_samples += 1

                
            
            print(f"{c.ct.name}:{j} total samples: {len(valid_idx)} / {len(visible_samples_pixel)}, ({verified_samples / quota})")

            vis[j] = verified_samples / quota

            if _show_debug_image:
                pp = (world_to_screen(p)[:2] * res).astype(int)

                for x in range(-7, 7):
                    for y in range(-7, 7):
                        debug[pp[1] + y, pp[0] + x] = np.array([1 - vis[j], vis[j], np.maximum(vis[j] - 0.5, 0)] + [1])
                        pass

        all_vis.append(vis)
    if _show_debug_image:
        write_image(debug.clip(0, 1), RENDER_DIR / "sample_mask.exr")
    return all_vis

def render_frame(scene: bpy.types.Scene):

    bpy.context.view_layer.update()

    if "EEVEE" in scene.render.engine:
        bpy.ops.object.lightprobe_cache_bake(subset='ALL')

    last_compositor = scene.compositing_node_group

    scene.compositing_node_group = bpy.data.node_groups[BASE_COMPOSITOR_NAME]

    # assumes not rendering an animation, or anything else that causes blender to add to the filepath
    Path(scene.render.filepath).unlink(missing_ok=True)
    clear_temporary_compositor_outputs(scene)

    bpy.ops.render.render()

    scene.compositing_node_group = last_compositor

    result = bpy.data.images.get("Render Result")
    if result is None:
        raise RuntimeError("No Render Result")

    keypoint_mask = read_image(FileOutputRef.KEYPOINT_MASK.path)

    return result, keypoint_mask

def labels_from_world(labels_world: dict[str, np.ndarray]) -> dict[str, dict[str, list]]:

    labels = {"world": {}, "screen": {}}

    try:
        world = np.array(list(labels_world.values()))
    except:
        print(labels_world.keys())
        raise ValueError("Invalid labels_world dict")
    screen = world_to_screen(world)

    for i, n in enumerate(labels_world.keys()):
        labels["world"][n] = world[i].tolist()
        labels["screen"][n] = screen[i].tolist()

    return labels

def make_label_json(scene, components: list[ComponentInstance], depsgraph, labels_world, meta, amodal_masks, masks, amodal_world_pass, world_pass):
    j = {}
    j["scene_labels"] = {key: labels_from_world(value) for key, value in labels_world.items()}

    j["scene_meta"] = meta

    j["instance_id_manifest"] = {}
    j["components"] = []

    rng = Random(x="keypoint_sample_seed_" + str(scene.synth_data_seed))
    keypoint_visibilities = get_all_keypoint_visibilities(rng, components, amodal_masks, masks, amodal_world_pass, world_pass, depsgraph)

    h, w = world_pass.shape[:2]

    j["width"] = w
    j["height"] = h
    j["blender_version_string"] = bpy.app.version_string
    j["commit_hash"] = get_git_commit_hash()
    j["git_dirty"] = get_git_dirty()

    for i, c in enumerate(components):
        j["instance_id_manifest"][c.obj.name] = component_id_to_instance_id(i)

        jc = {}
        jc["component_type"] = c.ct.name
        jc["instance_name"] = c.obj.name
        jc["aabb"] = get_realized_bounding_box_yolo(c.obj, depsgraph)
        jc["params"] = c.params
        jc["keypoints"] = {
            "world": c.keypoints_world.tolist(),
            "screen": world_to_screen(c.keypoints_world).tolist(),
            "label": c.ct.keypoint_names,
            "vis": keypoint_visibilities[i].tolist()
        }

        j["components"].append(jc)
    
    for n, i in STATIC_INSTANCE_IDS.items():
        j["instance_id_manifest"][n] = i

    j["component_types"] = {}

    for ct in ALL_COMPONENTS_LIST:
        j["component_types"][ct.name] = {
            "keypoint_names": ct.keypoint_names,
            "keypoint_radii": ct.keypoint_radii,
            "pin_keypoints": ct.pin_keypoints,
            "symmetric_keypoints": ct.symmetric_keypoints,
        }

    return j

def make_scene_labels(scene, file_name, components: list[ComponentInstance], depsgraph, labels_world, meta, amodal_masks, masks, amodal_world_pass, world_pass) -> SceneLabel:

    h, w = world_pass.shape[:2]

    instance_id_manifest = {c.obj.name: component_id_to_instance_id(i) for i, c in enumerate(components)}
    instance_id_manifest |= {
        n: i for n, i in STATIC_INSTANCE_IDS.items() 
    }

    rng = Random(x="keypoint_sample_seed_" + str(scene.synth_data_seed))
    keypoint_visibilities = get_all_keypoint_visibilities(rng, components, amodal_masks, masks, amodal_world_pass, world_pass, depsgraph)

    component_labels = []

    for i, c in enumerate(components):
        
        ordered_positions = np.array([c.labels_world[n] for n in c.ct.keypoint_names])

        keypoints = KeypointLabels(
            world=c.keypoints_world.tolist(),
            screen=world_to_screen(ordered_positions).tolist(),
            label=c.ct.keypoint_names,
            vis=keypoint_visibilities[i].tolist()
        )

        jc = ComponentLabel(
            component_type=c.ct.name,
            instance_name=c.obj.name,
            aabb=get_realized_bounding_box_yolo(c.obj, depsgraph),
            params=c.params,
            keypoints=keypoints
        )

        component_labels.append(jc)

    component_types = {
        ct.name:
        ComponentTypeLabel(
            keypoint_names=ct.keypoint_names,
            keypoint_radii=ct.keypoint_radii,
            pin_keypoints=ct.pin_keypoints,
            symmetric_keypoints=ct.symmetric_keypoints,
        )
        for ct in ALL_COMPONENTS_LIST
    }

    labels = SceneLabel(
        name=file_name,
        seed=scene.synth_data_seed,
        meta=meta,
        keypoints={key: labels_from_world(value) for key, value in labels_world.items()},
        instance_id_manifest=instance_id_manifest,
        width=w,
        height=h,
        blender_version_string=bpy.app.version_string,
        blender_app_build_hash=bpy.app.build_hash.decode(),
        platform=platform(),
        commit_hash=get_git_commit_hash(),
        git_dirty=get_git_dirty(),
        components=component_labels,
        component_types=component_types
    )
    
    return labels
    
def export_sample(scene: bpy.types.Scene, components: list[ComponentInstance], labels_world: dict, meta: dict, dir: Path, frame: int):
    frame = scene.synth_data_seed
    
    depsgraph = bpy.context.evaluated_depsgraph_get()

    amodal_masks, amodal_world = render_amodal_components(components, depsgraph)

    # --- main render ---
    render_result, keypoint_mask = render_frame(scene)

    masks, id_mask = parse_cryptomatte_masks(components)

    normal_img = read_image(FileOutputRef.NORMAL.path)
    world_img = read_image(FileOutputRef.WORLD.path)
    depth_img = read_image(FileOutputRef.DEPTH.path)

    name = f"breadboard_v1_{frame:05d}"
    amodal_masks_file = dir / f"images/amodal_masks/{name}.npz"
    id_mask_file = dir / f"images/masks/{name}.png"
    label_file = dir / f"labels/{name}.json"
    image_file = dir / f"images/rendered/{name}.png"

    normal_file = dir / f"images/normal/{name}.png"
    depth_file = dir / f"images/depth/{name}.exr"

    normal_file.parent.mkdir(parents=True, exist_ok=True)
    write_image(normal_img / 2 + 0.5, normal_file)

    depth_file.parent.mkdir(parents=True, exist_ok=True)
    write_image(depth_img.astype(np.float32), depth_file)

    amodal_masks_file.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(str(amodal_masks_file), masks=amodal_masks)

    id_mask_file.parent.mkdir(parents=True,exist_ok=True)
    write_image(id_mask.astype(np.uint16), id_mask_file)

    scene_labels = make_scene_labels(scene, name, components, depsgraph, labels_world, meta, amodal_masks=amodal_masks, masks=masks, amodal_world_pass=amodal_world, world_pass=world_img)

    label_schema.dump_label(scene_labels, label_file)

    bpy.data.images["Render Result"].save_render(
        str(image_file),
        scene=scene,
    )

def get_bpy_image(filepath, colorspace="Non-Color"):
    """Load an image, reusing the existing datablock if already loaded."""
    filename = os.path.basename(str(filepath))
    if filename in bpy.data.images:
        img = bpy.data.images[filename]
    else:
        img = bpy.data.images.load(str(filepath))
    img.colorspace_settings.name = colorspace
    return img

def set_floor_texture(filepath, rotation, uv_offset, uv_scale):
    mat = bpy.data.materials["TableMaterial"]
    nodes = mat.node_tree.nodes

    albedo = nodes["Base Color"]
    rough = nodes["Roughness"]
    disp = nodes["Displacement"]
    normal = nodes["Normal"]

    albedo.image = get_bpy_image(
        next(filepath.glob("*_diff_*.jpg"), None) or 
        next(filepath.glob("*_diffuse_*.jpg"), None) or
        next(filepath.glob("*_albedo_*.jpg"), None) or
        next(filepath.glob("*_col1_*.jpg")),

        colorspace="sRGB",
        )
    disp.image = get_bpy_image(
        next(filepath.glob("*_disp_*.jpg"), None) or
        next(filepath.glob("*_displacement_*.jpg"), None) or 
        next(filepath.glob("*_disp_*.exr"), None) or
        next(filepath.glob("*_displacement_*.exr"))
        )

    rough.image = get_bpy_image(next(filepath.glob("*_rough_*.jpg")))
    normal.image = get_bpy_image(
        next(filepath.glob("*_nor_gl_*.jpg"), None) or
        next(filepath.glob("*_nor_gl_*.png"))
        )

def set_environment_map(scene: bpy.types.Scene, filepath, rotation):
    world = scene.world
    env_node = world.node_tree.nodes["Environment Texture"]

    filename = os.path.basename(str(filepath))
    if filename in bpy.data.images:
        img = bpy.data.images[filename]
    else:
        img = bpy.data.images.load(str(filepath))

    env_node.image = img

    mapping = world.node_tree.nodes["Mapping"]
    mapping.inputs["Rotation"].default_value[0] = rotation[0]
    mapping.inputs["Rotation"].default_value[1] = rotation[1]
    mapping.inputs["Rotation"].default_value[2] = rotation[2]



from math import radians

def generate_lights(rng: Random):

    meta = {}
    labels_world = {}

    num_point_lights = max(0, rng.randint(-6, 3))
    num_area_lights = max(0, rng.randint(-6, 3))

    # Sun/HDRI occluder
    occluder_obj = bpy.data.objects["hdri-occluder"]
    
    occluder_seed = rng.randint(0, (1 << 16) - 1)
    occluder_thresh = rng.uniform(0.0, 1.0) * rng.uniform(0.5, 1.0)

    occluder_mod = occluder_obj.modifiers["shadow-caster"]

    set_input(occluder_mod, "Seed", occluder_seed)
    set_input(occluder_mod, "B", occluder_thresh)

    occluder_obj.update_tag()
    occluder_obj.data.update()

    meta["occluder"] = {
        "seed": occluder_seed,
        "threshold": occluder_thresh,
    }

    # Sun light
    enable_sun = rng.uniform(0.0, 1.0) < 0.33
    sun_obj = bpy.data.objects["Sun"]
    if enable_sun:
        sun_obj.hide_render = False
        sun_obj.hide_viewport = False
    else:
        sun_obj.hide_render = True
        sun_obj.hide_viewport = True
    
    direction = Vector((
            rng.uniform(-1.0, 1.0), 
            rng.uniform(-1.0, 1.0), 
            rng.uniform(-1.0, -0.3)
        )).normalized()

    sun_obj.rotation_mode = 'QUATERNION'
    sun_obj.rotation_quaternion = direction.to_track_quat('-Z', 'Y')

    sun_obj.data.energy = rng.uniform(4.0, 14.0)
    sun_obj.data.color.hsv = (
        rng.uniform(0.0, 1.0),
        rng.uniform(0.0, 1.0),
        rng.uniform(0.75, 1.0)
    )
    sun_obj.data.angle = radians(rng.uniform(0.25, 2.0))
    sun_obj.update_tag()

    meta["sun"] = {
        "enabled": enable_sun,
        "direction": np.asarray(direction).tolist(),
        "energy": sun_obj.data.energy,
        "hsv": sun_obj.data.color.hsv
    }

    # area light
    enable_area_light = True #rng.uniform(0.0, 1.0) < 0.3 or occluder_thresh > 0.8

    area_pos = Vector([
        rng.uniform(-10.0, 10.0),
        rng.uniform(-10.0, 10.0),
        rng.uniform(5.0, 15.0),
    ])

    area_min_energy = 200
    area_max_energy = 2500
    if area_pos.length > 8:
        area_min_energy = 600

    area_energy = rng.uniform(area_min_energy, area_max_energy)

    area_obj = bpy.data.objects["Area"]
    if enable_area_light:
        area_obj.hide_render = False
        area_obj.hide_viewport = False
    else:
        area_obj.hide_render = True
        area_obj.hide_viewport = True
    

    area_obj.matrix_world.translation = area_pos
    area_obj.data.color.hsv = (
        rng.uniform(0.0, 1.0),
        rng.uniform(0.0, 1.0),
        rng.uniform(0.75, 1.0)
    )
    area_obj.data.energy = area_energy
    area_obj.update_tag()

    labels_world["area_position"] = area_pos

    meta["area"] = {
        "enabled": enable_area_light,
        "energy": area_energy,
        "hsv": area_obj.data.color.hsv,
    }

    return labels_world, meta

def rejection_sample_class_objects(rng, ct: ComponentType, occupied_pins, weights=UNIFORM_WEIGHTS):
    config = PLACEMENT_CONFIG_TABLE[ct.name]

    remaining: int = 0

    if rng.random() < config.prob:
        remaining = rng.randint(config.count[0], config.count[1])
    else:
        remaining = 0

    for sample_iter in range(3):
        if remaining <= 0:
            break

        results = [ct.place(rng, occupied_pins, weights) for _ in range(remaining)]
        placements = [p for p in results if p is not None]
        candidates = [ct.build(p, ct.sample(rng, p)) for p in placements]

        timer_start("depsgraph viewlayer")
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        timer_end()

        timer_start("build BVH")
        for c in candidates:
            c.update_bvh(depsgraph)
        timer_end()

        all_components = candidates + COMPONENTS

        def is_candidate(index):
            return index < len(candidates)

        colliding = set()
        
        timer_start("intersection check")
        for i in range(len(candidates)):
            for j in range(i + 1, len(all_components)):
                c1 = all_components[i]
                c2 = all_components[j]

                if i in colliding or j in colliding:
                    continue

                intersect = c1.bvh.overlap(c2.bvh)

                if not intersect:
                    continue

                if not is_candidate(j):
                    colliding.add(i)
                else:
                    colliding.add(rng.choice([i, j]))
        timer_end()
        
        COMPONENTS.extend([candidates[i] for i in range(len(candidates)) if i not in colliding])

        remaining = 0
        for i in colliding:
            remove_component(candidates[i], occupied_pins)
            remaining += 1
    
    return remaining

def randomize_camera(rng, scene: bpy.types.Scene):
    obj = scene.camera

    if obj is None:
        raise RuntimeError("No active camera found in scene")

    obj.animation_data_clear()

    is_easy_pose = rng.uniform(0.0, 1.0) < 1/2

    def move_camera():

        left_right = rng.uniform(0.0, 1.0)
        ud_range = np.array([8, 25])

        if is_easy_pose:
            left_right = rng.uniform(0.0, 0.1)
            ud_range = np.array([15, 25])

        camera_pos = Vector([
            rng.uniform(-15, 15) * left_right,
            rng.uniform(-15, 15) * left_right,
            rng.uniform(ud_range[0], ud_range[1]),
        ])

        camera_target_local = np.array([
            rng.uniform(-0.25, 1.25),
            rng.uniform(-0.5, 1.5),
            0
        ])

        if is_easy_pose:
            camera_target_local = np.array([
                rng.uniform(0.25, 0.75),
                rng.uniform(0.25, 0.75),
                0
            ])


        fov_min = np.deg2rad(20)
        fov_max = np.deg2rad(90)

        if is_easy_pose:
            fov_min = np.deg2rad(25)
            fov_max = np.deg2rad(70)

        fov_fac = rng.uniform(0.0, 1.0)

        ud_fac = (camera_pos.z - ud_range[0]) / (ud_range[1] - ud_range[0])

        fov_fac = (fov_fac * fov_fac) * ud_fac + (np.sqrt(fov_fac)) * (1.0 - ud_fac)

        fov = fov_min + fov_fac * (fov_max - fov_min)

        camera_target = bb_local_to_world(np.array([camera_target_local]))[0]

        camera_dir = camera_target - camera_pos

        
        roll = rng.uniform(0.0, 0.05)

        if is_easy_pose:
            roll = rng.uniform(0.0, 0.01)

        obj.rotation_mode = 'XYZ'

        obj.rotation_euler = Vector(camera_dir).to_track_quat(
            '-Z', 'Y'
        ).to_euler()

        obj.rotation_euler.rotate_axis('Z', roll)

        # obj.matrix_world.translation = camera_pos
        obj.location = camera_pos

        obj.data.lens = (
            obj.data.sensor_width /
            (2.0 * np.tan(fov / 2.0))
        )

        bpy.context.view_layer.update()

    bb_area = 0

    def check_camera():
        bb_corners_local = np.array([
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [1, 1, 0]
        ]) * 1.1 - np.array([0.05, 0.05, 0])
        bb_corners = bb_local_to_world(bb_corners_local)

        bb_corners_screen = world_to_screen(bb_corners)[:, 0:2]

        if any(bb_corners_screen.flatten() < 0.0) or any(bb_corners_screen.flatten() > 1.0):
            return False
        
        bb_min = np.min(bb_corners_screen, axis=0)
        bb_max = np.max(bb_corners_screen, axis=0)

        bb_size = bb_max - bb_min

        bb_area = bb_size[0] * bb_size[1]

        width_thresh = 0.7
        if is_easy_pose:
            width_thresh=0.85

        if bb_size[0] < width_thresh:
            return False

        return True
    
    attempts = 0
    max_attempts = 100000
    move_camera()
    while not check_camera():
        attempts += 1
        if attempts > max_attempts:
            print(f"Error: over {max_attempts} attempts made to generate camera pose, continuing ayway")
            break
        move_camera()
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    render = scene.render

    render_scale = render.resolution_percentage / 100
    width = int(render.resolution_x * render_scale)
    height = int(render.resolution_y * render_scale)

    proj = obj.calc_matrix_camera(
            depsgraph, 
            x=width, 
            y=height, 
            scale_x=render.pixel_aspect_x, 
            scale_y=render.pixel_aspect_y
        )

    meta = {
        "easy": is_easy_pose,
        "rotation": list(obj.rotation_euler),
        "position": list(obj.location),
        "camera_matrix_world": np.array(obj.matrix_world).tolist(),
        "camera_view": np.array(obj.matrix_world.normalized().inverted()).tolist(),
        "camera_proj": np.array(proj).tolist(),
        "lens": float(obj.data.lens),
        "board_bb_area": bb_area,
        "attempts": attempts,
        "max_attempts": max_attempts,
        "track": "-Z",
        "up": "Y",
    }
    labels = {}

    return labels, meta

def render_amodal_components(components: list[ComponentInstance], depsgraph: bpy.types.Depsgraph):
    scene = bpy.context.scene
    render = scene.render
    if scene.eevee is None:
        print("Error: Evee is None")
        return None

    evee: bpy.types.SceneEEVEE = scene.eevee

    old_rt = evee.use_raytracing
    old_transparent = render.film_transparent
    old_shadows = evee.use_shadows

    old_compositing_node_group = scene.compositing_node_group

    old_compositing = render.use_compositing
    old_render_samples = evee.taa_render_samples

    old_render_filepath = render.filepath

    old_render_use_border = render.use_border
    old_render_use_crop_to_border = render.use_crop_to_border
    old_render_border_min_x = render.border_min_x
    old_render_border_min_y = render.border_min_y
    old_render_border_max_x = render.border_max_x
    old_render_border_max_y = render.border_max_y

    evee.use_raytracing = False
    render.film_transparent = True
    evee.use_shadows = False
    render.use_compositing = True
    evee.taa_render_samples = 16

    render.use_border = True
    render.use_crop_to_border = True

    scene.compositing_node_group = bpy.data.node_groups[AMODAL_COMPOSITOR_NAME]

    original_visibility = {obj: obj.hide_render for obj in scene.objects}

    for o in original_visibility.keys():
        o.hide_render = True
    
    h_out = int(render.resolution_y * render.resolution_percentage / 100)
    w_out = int(render.resolution_x * render.resolution_percentage / 100)
    r = np.array([w_out, h_out])

    masks = np.zeros((len(components), h_out, w_out), dtype=np.float32)
    worlds = np.zeros((len(components), h_out, w_out, 3), dtype=np.float32)

    try:
        for i, c in enumerate(components):
            
            smin, smax = get_realized_aabb(c.obj, depsgraph)

            pad = 0.00
            bmin = np.clip(smin - pad, 0, 1)
            bmax = np.clip(smax + pad, 0, 1)

            render.border_min_x, render.border_max_x = bmin[0], bmax[0]
            render.border_min_y, render.border_max_y = bmin[1], bmax[1]

            c.obj.hide_render = False

            render.filepath = old_render_filepath + ".mask.png"

            Path(render.filepath).unlink(missing_ok=True)
            clear_temporary_compositor_outputs(scene)


            ret = bpy.ops.render.render(write_still=True)
            print(ret)

            c.obj.hide_render = True
                    
            render_result = bpy.data.images.get("Render Result")
            if render_result:
                pixels = read_image(render.filepath, format=oiio.TypeFloat)

                world = read_image(FileOutputRef.AMODAL_WORLD.path)
                
                h, w = pixels.shape[:2]

                mask = pixels[:, :, 3]

                pmin = (bmin * r).astype(int)

                # bottom up to top down
                pmin[1] = h_out - (pmin[1] + h)

                masks[i, pmin[1]:pmin[1] + h, pmin[0]:pmin[0] + w] = mask
                worlds[i, pmin[1]:pmin[1] + h, pmin[0]:pmin[0] + w] = world

            else:
                raise RuntimeError(f"No Render Result after rendering {c.obj.name if c.obj else "Invalid component"}")
    finally:

        evee.use_raytracing = old_rt
        render.film_transparent = old_transparent
        evee.use_shadows = old_shadows
        render.use_compositing = old_compositing
        evee.taa_render_samples = old_render_samples
        render.filepath = old_render_filepath

        render.use_border         = old_render_use_border
        render.use_crop_to_border = old_render_use_crop_to_border
        render.border_min_x       = old_render_border_min_x
        render.border_min_y       = old_render_border_min_y
        render.border_max_x       = old_render_border_max_x
        render.border_max_y       = old_render_border_max_y

        scene.compositing_node_group = old_compositing_node_group

        for o, v in original_visibility.items():
            o.hide_render = v

    return masks, worlds

def parse_cryptomatte_masks(components: list[ComponentInstance]) -> tuple[np.ndarray, np.ndarray]:
    manifest = read_cryptomatte_manifest(FileOutputRef.CRYPTOMATTE.path)

    images = read_multilayer_exr_subimages(FileOutputRef.CRYPTOMATTE.path)

    # r0 g0 b0 a0 r1 g1 b1 a1
    # hash0 cov0 hash1 cov1 hash2 cov2 hash3 cov3
    arr = np.concatenate(images, axis=-1)

    ids = arr.view(np.uint32)[..., 0::2]         # (H, W, 4) hashes
    cov = arr[..., 1::2]  

    nc = len(components)
    h, w = images[0].shape[:2]

    masks = np.zeros((nc, h, w), dtype=np.float32)
    id_mask = np.zeros((masks.shape[1], masks.shape[2]), dtype=np.uint16)

    for i, c in enumerate(components):
        crypto_id = manifest.get(c.obj.name)
        if crypto_id is None:
            continue
        masks[i] = np.sum(cov * (ids == crypto_id), axis=-1)
        id_mask[ids[..., 0] == crypto_id] = component_id_to_instance_id(i)

    for n, i in STATIC_INSTANCE_IDS.items():
        crypto_id = manifest.get(n)
        if crypto_id is None:
            continue
        id_mask[ids[..., 0] == crypto_id] = i

    return masks, id_mask

