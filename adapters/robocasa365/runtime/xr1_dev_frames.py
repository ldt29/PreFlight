"""Persist the latest policy-visible camera frames for offline DEV diagnosis."""
from pathlib import Path
import numpy as np
from PIL import Image


def save_frames(directory, call, videos):
    if type(call) is not int or call < 0:
        raise ValueError("invalid call")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    saved = {}
    for key, history in sorted(videos.items()):
        if not isinstance(key, str) or not key.startswith("video.") or not key.replace(".", "").replace("_", "").isalnum():
            raise ValueError("invalid camera key")
        a = np.asarray(history)
        if a.ndim != 4 or a.shape[-1] != 3 or a.dtype != np.uint8 or not len(a):
            raise ValueError("invalid RGB history")
        path = directory / (f"{call:06d}_" + key.replace(".", "_") + ".png")
        with path.open("xb") as stream:
            Image.fromarray(a[-1], "RGB").save(stream, format="PNG")
        saved[key] = path.name
    return saved
