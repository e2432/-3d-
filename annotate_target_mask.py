"""Create a binary target mask from polygon clicks or explicit points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_points(value: str) -> list[tuple[float, float]]:
    points = []
    for item in value.split(";"):
        x_text, y_text = item.split(",")
        points.append((float(x_text), float(y_text)))
    if len(points) < 3:
        raise ValueError("at least three polygon points are required")
    return points


def interactive_points(image: np.ndarray) -> list[tuple[float, float]]:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(12, 8))
    axis.imshow(image)
    axis.set_title("Click target boundary points, then press Enter")
    points = plt.ginput(n=-1, timeout=0)
    plt.close(figure)
    if len(points) < 3:
        raise ValueError("at least three polygon points are required")
    return [(float(x), float(y)) for x, y in points]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--polygon-json", required=True)
    parser.add_argument(
        "--points",
        help="semicolon-separated points, for example 40,260;150,178;247,215;155,330",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    image = np.asarray(Image.open(image_path).convert("RGB"))
    points = parse_points(args.points) if args.points else interactive_points(image)

    mask = Image.new("L", (image.shape[1], image.shape[0]), 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(output_path)

    polygon_path = Path(args.polygon_json)
    polygon_path.parent.mkdir(parents=True, exist_ok=True)
    polygon_path.write_text(
        json.dumps(
            {
                "image": str(image_path),
                "mask": str(output_path),
                "image_shape": [int(image.shape[0]), int(image.shape[1])],
                "polygon_xy": [[x, y] for x, y in points],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved mask: {output_path}")
    print(f"saved polygon: {polygon_path}")


if __name__ == "__main__":
    main()
