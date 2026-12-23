#!/usr/bin/env python3
"""Step 1: generate the source image and the naive edit for every object.

Source prompt: "a <source color> <object>". Naive prompt: "a <new color> <object>".
Every generation gets its own random seed.
"""
import argparse
import json

from common import add_common_args, load_config, rand_seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    args = ap.parse_args()

    from models.diffusion import get_diffusion_model
    model = get_diffusion_model("flux-klein", device="cuda")
    for e in load_config(args.limit):
        d = args.output_dir / e["tag"]
        d.mkdir(parents=True, exist_ok=True)
        if (d / "source.png").exists() and (d / "naive.png").exists():
            print(f"[{e['tag']}] skip (exists)")
            continue
        source = f"a {e['src_color']} {e['object']}"
        naive = f"a {e['dst_color']} {e['object']}"
        s1, s2 = rand_seed(), rand_seed()
        model.generate(source, seed=s1).save(d / "source.png")
        model.generate(naive, seed=s2).save(d / "naive.png")
        (d / "source_meta.json").write_text(json.dumps(
            {**e, "source_prompt": source, "naive_prompt": naive,
             "seed_source": s1, "seed_naive": s2}, indent=2))
        print(f"[{e['tag']}] source='{source}' naive='{naive}'")


if __name__ == "__main__":
    main()
