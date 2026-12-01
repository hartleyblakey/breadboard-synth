import json
from pathlib import Path
from typing import Any
from dataclasses import dataclass, asdict

SCHEMA_VERSION = 4

@dataclass
class KeypointLabels:
    world: list[list[float]] # (n, 3)
    screen: list[list[float]] # (n, 3)
    label: list[str] # (n,)
    vis: list[float] # (n,) 0..1 visibility fraction

@dataclass
class ComponentLabel:
    component_type: str
    instance_name: str
    aabb: list[float] # YOLO style cx, cy, sx, sy aabb
    params: dict[str, Any] # component specififc metadata like color or noise scale
    keypoints: KeypointLabels

@dataclass
class ComponentTypeLabel:
    keypoint_names: list[str]
    keypoint_radii: list[list[float]]
    pin_keypoints: list[str]
    symmetric_keypoints: list[list[tuple[str, str]]]

@dataclass
class SceneLabel:
    name: str
    seed: int
    width: int
    height: int
    blender_version_string: str
    blender_app_build_hash: str
    platform: str
    commit_hash: str | None
    git_dirty: bool | None
    keypoints: dict[str, dict[str, Any]]
    meta: dict
    instance_id_manifest: dict[str, int]
    component_types: dict[str, ComponentTypeLabel]
    components: list[ComponentLabel]
    schema_version: int = SCHEMA_VERSION

def dump_label(label: SceneLabel, path: Path) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path, "w") as f:
        json.dump(asdict(label), f)