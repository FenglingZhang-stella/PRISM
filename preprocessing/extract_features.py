"""Optional, local Prov-GigaPath encoding. Cached features need no foundation model."""
import os
from pathlib import Path

import numpy as np


def extract_features(rgb, pixels, resolution):
    if not os.getenv("GIGAPATH_WEIGHTS"):
        raise ValueError("Supply cached features or set GIGAPATH_WEIGHTS to the local weight directory")
    import timm
    import torch
    from torchvision import transforms

    root = Path(os.environ["GIGAPATH_WEIGHTS"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if resolution == "spot" and device.type != "cuda":
        raise RuntimeError("The GigaPath slide encoder needs CUDA. Use cached features on CPU.")
    tile = timm.create_model(
        "vit_giant_patch14_dinov2", pretrained=False, img_size=224, in_chans=3,
        patch_size=16, embed_dim=1536, depth=40, num_heads=24, init_values=1e-5,
        mlp_ratio=5.33334, num_classes=0,
    )
    tile.load_state_dict(torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True))
    tile.eval().to(device)
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    centers = np.floor(pixels) if resolution == "spot" else np.rint(pixels)
    origins = centers.astype(int) - 128
    batches = []
    with torch.inference_mode():
        for start in range(0, len(origins), 16):
            patches = [transform(rgb.crop((x, y, x+256, y+256))) for x, y in origins[start:start+16]]
            batches.append(tile(torch.stack(patches).to(device)).float().cpu())
        del tile
        features = torch.cat(batches)
        if features.shape != (len(origins), 1536):
            raise ValueError(f"Expected GigaPath tile features [N, 1536], got {tuple(features.shape)}")
        if resolution == "cell":
            return features.numpy()
        from gigapath.slide_encoder import create_model

        slide = create_model(str((root / "slide_encoder.pth").resolve(strict=True)),
                             "gigapath_slide_enc12l768d", 1536, global_pool=False)
        slide.eval().to(device)
        positions = torch.tensor(origins, dtype=torch.float32, device=device)[None]
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            layers = slide(features[None].to(device), positions, all_layer_embed=True)
        if not isinstance(layers, (tuple, list)) or not layers:
            raise ValueError("Expected a sequence of GigaPath slide embeddings")
        vector = layers[-1]
        if vector.shape != (1, 768):
            raise ValueError(f"Expected the slide CLS vector [1, 768], got {tuple(vector.shape)}")
        return torch.cat((vector.float().cpu().expand(len(features), -1), features), 1).numpy()
