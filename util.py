import subprocess
from debug import PRINT_DEBUG
import json
from typing import Any
import bpy
import numpy as np
from pathlib import Path
import struct
import OpenImageIO as oiio

def get_git_commit_hash() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(bpy.data.filepath).resolve().parent,
            text=True,
        ).strip()
    except:
        return None

def get_git_dirty() -> bool | None:
    try:
        return bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=Path(bpy.data.filepath).resolve().parent,
            text=True,
        ).strip())
    except:
        return None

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

    if PRINT_DEBUG:
        print(f"Read image {Path(filepath).stem}: {spec.width} x {spec.height} x {spec.nchannels} x {spec.depth}, dtype={spec.format} in, {arr.dtype} out")
    return arr

def read_multilayer_exr_subimages(filepath) -> np.ndarray:
    images = []

    inp = oiio.ImageInput.open(str(filepath))
    if inp is None:
        raise IOError(oiio.geterror())

    try: 
        i = 0
        while inp.seek_subimage(i, 0):
            spec = inp.spec()
            arr = inp.read_image(i, 0, 0, spec.nchannels, spec.format)
            images.append(arr)
            i += 1
    finally:
        inp.close()
    
    return images

def write_image(pixels: np.ndarray, filepath, format=None):
    buf = oiio.ImageBuf(pixels)
    buf.write(str(filepath))


def transform_points_affine(points: np.typing.ArrayLike, affine: np.ndarray) -> np.ndarray:
    points_np = np.array(points)

    points_flat = np.reshape(points_np, (-1, 3)).astype(float)

    rotscale = affine[:3, :3]
    trans = affine[:3, 3]

    points_flat = points_flat @ rotscale.T + trans

    return points_flat.reshape(points_np.shape)


# ------------------------------------------------------------------------------
# taken from https://github.com/wc-duck/pymmh3/blob/master/pymmh3.py
import sys as _sys
if (_sys.version_info > (3, 0)):
    def xrange( a, b, c ):
        return range( a, b, c )
    def xencode(x):
        if isinstance(x, bytes) or isinstance(x, bytearray):
            return x
        else:
            return x.encode()
else:
    def xencode(x):
        return x
del _sys

def mm3hash_u32( key, seed = 0x0 ):
    ''' Implements 32bit murmur3 hash. '''

    key = bytearray( xencode(key) )

    def fmix( h ):
        h ^= h >> 16
        h  = ( h * 0x85ebca6b ) & 0xFFFFFFFF
        h ^= h >> 13
        h  = ( h * 0xc2b2ae35 ) & 0xFFFFFFFF
        h ^= h >> 16
        return h

    length = len( key )
    nblocks = int( length / 4 )

    h1 = seed

    c1 = 0xcc9e2d51
    c2 = 0x1b873593

    # body
    for block_start in xrange( 0, nblocks * 4, 4 ):
        # ??? big endian?
        k1 = key[ block_start + 3 ] << 24 | \
             key[ block_start + 2 ] << 16 | \
             key[ block_start + 1 ] <<  8 | \
             key[ block_start + 0 ]
             
        k1 = ( c1 * k1 ) & 0xFFFFFFFF
        k1 = ( k1 << 15 | k1 >> 17 ) & 0xFFFFFFFF # inlined ROTL32
        k1 = ( c2 * k1 ) & 0xFFFFFFFF
        
        h1 ^= k1
        h1  = ( h1 << 13 | h1 >> 19 ) & 0xFFFFFFFF # inlined ROTL32
        h1  = ( h1 * 5 + 0xe6546b64 ) & 0xFFFFFFFF

    # tail
    tail_index = nblocks * 4
    k1 = 0
    tail_size = length & 3

    if tail_size >= 3:
        k1 ^= key[ tail_index + 2 ] << 16
    if tail_size >= 2:
        k1 ^= key[ tail_index + 1 ] << 8
    if tail_size >= 1:
        k1 ^= key[ tail_index + 0 ]
    
    if tail_size > 0:
        k1  = ( k1 * c1 ) & 0xFFFFFFFF
        k1  = ( k1 << 15 | k1 >> 17 ) & 0xFFFFFFFF # inlined ROTL32
        k1  = ( k1 * c2 ) & 0xFFFFFFFF
        h1 ^= k1

    #finalization
    unsigned_val = fmix( h1 ^ length )
    return unsigned_val
    # original was signed
    # if unsigned_val & 0x80000000 == 0:
    #     return unsigned_val
    # else:
    #     return -( (unsigned_val ^ 0xFFFFFFFF) + 1 )
# taken from https://github.com/wc-duck/pymmh3/blob/master/pymmh3.py
# ------------------------------------------------------------------------------


# https://raw.githubusercontent.com/Psyop/Cryptomatte/master/specification/cryptomatte_specification.pdf
# with mm3.hash() replaced by the vendored python implementation above
def mm3hash_float(name):
    hash_32 = mm3hash_u32(name)#mmh3.hash(name)
    exp = hash_32 >> 23 & 255
    if (exp == 0) or (exp == 255):
        hash_32 ^= 1 << 23
    packed = struct.pack('<L', hash_32 & 0xffffffff)
    return struct.unpack('<f', packed)[0]


def read_cryptomatte_manifest(filepath) -> dict[str, int]:
    inp = oiio.ImageInput.open(str(filepath))
    if inp is None:
        raise IOError(oiio.geterror())
    try:
        spec = inp.spec()

    finally:
        inp.close()

    manifest = {}

    for attr in spec.extra_attribs:
        parts = attr.name.split("/")

        # looking for e.g. 'cryptomatte/f42029d/manifest' string
        if len(parts) != 3 or parts[0] != "cryptomatte" or parts[2] != "manifest":
            continue
        
        manifest.update({k: int(v, 16) for k, v in json.loads(attr.value).items()})
    
    return manifest
        


    
