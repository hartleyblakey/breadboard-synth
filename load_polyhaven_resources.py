# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "requests>=2.34.2",
# ]
# ///

# AI Assisted

from pathlib import Path, PurePosixPath

import requests
import json

from urllib.parse import urlparse

API_BASE = "https://api.polyhaven.com"

MANIFEST_FILE = "resources/polyhaven_manifest.json"

BASE_DIR = Path("resources/polyhaven")
TEXTURE_DIR = BASE_DIR / "textures"
HDRI_DIR = BASE_DIR / "hdris"

def get_asset_info(name: str) -> dict:
    resp = requests.get(f"{API_BASE}/files/{name}")
    resp.raise_for_status()
    return resp.json()

def download_texture(name: str, settings: dict):
    info = get_asset_info(name)
    res = settings["res"]
    formats = settings["format"]
    
    for map, format in formats.items():
        url = info[map][res][format]["url"]
        filename = PurePosixPath(urlparse(url).path).name
        save_dir = TEXTURE_DIR / name
        save_dir.mkdir(parents=True, exist_ok=True)
        
        response = requests.get(url)
        with open(str(save_dir / filename), "wb") as f:
            f.write(response.content)


def download_hdri(name: str, settings: dict):
    info = get_asset_info(name)
    res = settings["res"]
    format = settings["format"]

    url = info["hdri"][res][format]["url"]
    filename = PurePosixPath(urlparse(url).path).name
    save_dir = HDRI_DIR / name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    response = requests.get(url)
    with open(str(save_dir / filename), "wb") as f:
        f.write(response.content)




with open(MANIFEST_FILE, 'r') as file:
    manifest = json.load(file)

for texture in manifest["textures"]:
    download_texture(texture, manifest["texture_settings"])

for hdri in manifest["hdris"]:
    download_hdri(hdri, manifest["hdri_settings"])
