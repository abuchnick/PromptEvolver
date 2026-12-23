#!/usr/bin/env python3
"""Step 6: put all results in one image, one row per object."""
import argparse

from PIL import Image, ImageDraw

from common import add_common_args, load_config

COLUMNS = [("source", "Source"), ("naive", "Naive"), ("ours", "Ours"), ("kontext", "Kontext")]
SIZE, LABEL = 300, 24


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    args = ap.parse_args()

    config = load_config(args.limit)
    grid = Image.new("RGB", (SIZE * len(COLUMNS), (SIZE + LABEL) * len(config)), "white")
    draw = ImageDraw.Draw(grid)
    for i, e in enumerate(config):
        y = i * (SIZE + LABEL)
        for j, (name, title) in enumerate(COLUMNS):
            path = args.output_dir / e["tag"] / f"{name}.png"
            color = e["src_color"] if name == "source" else e["dst_color"]
            draw.text((j * SIZE + 6, y + 6), f"{title}: {color} {e['object']}", fill="black")
            if path.exists():
                image = Image.open(path).convert("RGB").resize((SIZE, SIZE))
                grid.paste(image, (j * SIZE, y + LABEL))
    out = args.output_dir / "grid.png"
    grid.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
