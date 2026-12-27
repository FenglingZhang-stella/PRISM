"""Read RGB windows from ordinary images, memory maps and tiled OME-TIFFs."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile


class TiffImage:
    def __init__(self, path):
        self.path = path
        with tifffile.TiffFile(path) as file:
            series = file.series[0]
            axes, shape = series.axes, series.shape
            if series.dtype != np.uint8 or len(shape) != 3:
                raise ValueError("Expected an 8-bit RGB TIFF")
            self.planar = axes[-2:] == "YX"
            channels = shape[0] if self.planar else shape[-1]
            if channels != 3:
                raise ValueError("Expected three RGB channels")
            self.height, self.width = shape[-2:] if self.planar else shape[:2]
            self.size = (self.width, self.height)
            page = series.pages[0]
            self.tiled = page.is_tiled
            if self.tiled:
                self.th, self.tw = page.tilelength, page.tilewidth
                self.cols = (self.width + self.tw - 1) // self.tw
                self.rows = (self.height + self.th - 1) // self.th
        if self.tiled:
            self.tile = lru_cache(maxsize=16)(self._tile)
        else:
            self.array = tifffile.imread(path, series=0, out="memmap")
            if self.planar:
                self.array = np.moveaxis(self.array, 0, -1)

    def _tile(self, row, col):
        with tifffile.TiffFile(self.path) as file:
            pages = file.series[0].pages
            channels = []
            for c in range(3 if self.planar else 1):
                page = pages[c] if len(pages) > 1 else pages[0]
                index = row * self.cols + col
                if len(pages) == 1:
                    index += c * self.rows * self.cols
                file.filehandle.seek(page.dataoffsets[index])
                encoded = file.filehandle.read(page.databytecounts[index])
                data, _, _ = page.decode(encoded, index, jpegtables=page.keyframe.jpegtables)
                channels.append(data[0])
            return np.concatenate(channels, axis=-1)

    def crop(self, box):
        left, top, right, bottom = box
        out = np.zeros((bottom - top, right - left, 3), dtype=np.uint8)
        x0, y0 = max(left, 0), max(top, 0)
        x1, y1 = min(right, self.width), min(bottom, self.height)
        if self.tiled:
            for row in range(y0 // self.th, (y1 - 1) // self.th + 1):
                for col in range(x0 // self.tw, (x1 - 1) // self.tw + 1):
                    x, y = col * self.tw, row * self.th
                    a, b = max(x, x0), max(y, y0)
                    u, v = min(x + self.tw, x1), min(y + self.th, y1)
                    tile = self.tile(row, col)
                    out[b-top:v-top, a-left:u-left] = tile[b-y:v-y, a-x:u-x]
        else:
            out[y0-top:y1-top, x0-left:x1-left] = self.array[y0:y1, x0:x1]
        return Image.fromarray(out)

    def save(self, path):
        self.crop((0, 0, self.width, self.height)).save(path)


def read_image(path):
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        return TiffImage(path)
    with Image.open(path) as image:
        return image.convert("RGB")
