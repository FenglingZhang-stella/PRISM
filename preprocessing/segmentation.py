"""Use the original HoVer-Net tile CLI in its own environment."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scipy.io import loadmat


def segment(rgb):
    if not os.getenv("HOVERNET_ROOT") or not os.getenv("HOVERNET_WEIGHTS"):
        raise ValueError("Provide --mask or set HOVERNET_ROOT and HOVERNET_WEIGHTS for HoVer-Net")
    root = Path(os.environ["HOVERNET_ROOT"]).resolve(strict=True)
    checkpoint = Path(os.environ["HOVERNET_WEIGHTS"]).resolve(strict=True)
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "input"
        source.mkdir()
        rgb.save(source / "region.png")
        output = Path(tmp) / "segmented"
        subprocess.run([
            os.getenv("HOVERNET_PYTHON", sys.executable), str(root / "run_infer.py"),
            "--model_mode=original", f"--model_path={checkpoint}", "--nr_types=0",
            "--nr_inference_workers=1", "--nr_post_proc_workers=1", "tile",
            f"--input_dir={source}", f"--output_dir={output}",
        ], cwd=tmp, check=True)
        return loadmat(output / "mat" / "region.mat")["inst_map"]
