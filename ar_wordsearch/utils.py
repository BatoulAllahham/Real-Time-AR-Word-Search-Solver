
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
def get_image_path(filename: str) -> str:
    search_dirs = ["../Images", "Images", "."]

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        search_dirs.extend([
            os.path.join(script_dir, "Images"),
            os.path.join(script_dir, "..", "Images"),
            script_dir,
        ])
    except NameError:
        pass

    for folder in search_dirs:
        path = os.path.normpath(os.path.join(folder, filename))
        if os.path.exists(path):
            return path

    raise FileNotFoundError(f"Cannot find the image '{filename}' in: {search_dirs}")