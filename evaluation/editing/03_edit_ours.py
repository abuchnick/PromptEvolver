#!/usr/bin/env python3
"""Step 3: swap the color in each recovered prompt and generate a new image."""
import argparse
import json

from common import add_common_args, load_config, rand_seed, swap_color


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    args = ap.parse_args()

    from models.diffusion import get_diffusion_model
    model = get_diffusion_model("flux-klein", device="cuda")
    for e in load_config(args.limit):
        d = args.output_dir / e["tag"]
        if (d / "ours.png").exists():
            print(f"[{e['tag']}] skip (exists)")
            continue
        results = sorted(d.glob("inversion/**/results.json"))
        if not results:
            print(f"[{e['tag']}] no recovered prompt, run step 2 first")
            continue
        recovered = json.loads(results[0].read_text())["best_prompt"]
        edited, swapped = swap_color(recovered, e["src_color"], e["dst_color"])
        if not swapped:
            print(f"[{e['tag']}] WARNING: no color word found in the recovered prompt")
        seed = rand_seed()
        model.generate(edited, seed=seed).save(d / "ours.png")
        (d / "ours_meta.json").write_text(json.dumps(
            {"recovered_prompt": recovered, "edited_prompt": edited,
             "swapped": swapped, "seed": seed}, indent=2))
        print(f"[{e['tag']}] {swapped} -> {e['dst_color']}")


if __name__ == "__main__":
    main()
