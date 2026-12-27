def prepare_spot(positions):
    if positions is None or not {"pixel_x", "pixel_y"} <= set(positions):
        raise ValueError("Expected id,pixel_x,pixel_y for spatial positions")
    if "x" not in positions and "y" not in positions:
        positions[["x", "y"]] = positions[["pixel_x", "pixel_y"]]
    if not {"x", "y"} <= set(positions):
        raise ValueError("Provide both x and y for spatial coordinates")
    return positions
