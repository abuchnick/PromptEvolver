#!/usr/bin/env python3
"""Step 4: edit every source image with FLUX.1-Kontext, the reference editor."""
import argparse
import json

from common import add_common_args, load_config, rand_seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    args = ap.parse_args()

    import torch
    from diffusers import FluxKontextPipeline
    from PIL import Image
    pipe = FluxKontextPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16
    ).to("cuda")
    for e in load_config(args.limit):
        d = args.output_dir / e["tag"]
        if (d / "kontext.png").exists():
            print(f"[{e['tag']}] skip (exists)")
            continue
        instruction = f"Change the color of the {e['object']} to {e['dst_color']}."
        seed = rand_seed()
        image = pipe(
            image=Image.open(d / "source.png").convert("RGB"), prompt=instruction,
            num_inference_steps=28, guidance_scale=2.5,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]
        image.save(d / "kontext.png")
        (d / "kontext_meta.json").write_text(
            json.dumps({"instruction": instruction, "seed": seed}, indent=2))
        print(f"[{e['tag']}] {instruction}")


if __name__ == "__main__":
    main()
