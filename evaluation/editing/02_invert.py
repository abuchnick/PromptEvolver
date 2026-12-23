#!/usr/bin/env python3
"""Step 2: recover a prompt for every source image with PromptEvolver."""
import argparse
import subprocess
import sys

from common import REPO, add_common_args, load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--population-size", type=int, default=10)
    ap.add_argument("--num-generations", type=int, default=4)
    args = ap.parse_args()

    for e in load_config(args.limit):
        d = args.output_dir / e["tag"]
        if list(d.glob("inversion/**/results.json")):
            print(f"[{e['tag']}] skip (exists)")
            continue
        subprocess.run([
            sys.executable, str(REPO / "src" / "evo_pipeline.py"),
            "--input-images", str(d / "source.png"),
            "--output-dir", str(d / "inversion"),
            "--evolution-mode", "ga",
            "--vlm-model", "qwen-3-vl",
            "--diffusion-model", "flux-klein",
            "--similarity-model", "dreamsim",
            "--population-size", str(args.population_size),
            "--num-generations", str(args.num_generations),
            "--eval-seeds", "1",
            "--disable-wandb",
        ], check=True)


if __name__ == "__main__":
    main()
