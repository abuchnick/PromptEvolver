"""Shared helpers for the editing experiment."""

import base64
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_OUTPUT = Path("output_editing")
JUDGE_MODEL = "OpenGVLab/InternVL3_5-30B-A3B-HF"

# common shades the VLM might use for each base color
SHADES = {
    "red":    ["crimson", "scarlet", "burgundy", "maroon", "ruby", "cherry", "red"],
    "blue":   ["navy", "azure", "cobalt", "royal blue", "sky blue", "blue"],
    "green":  ["emerald", "lime", "olive", "forest green", "green"],
    "yellow": ["golden", "amber", "mustard", "yellow"],
    "orange": ["tangerine", "amber", "orange"],
    "purple": ["violet", "lavender", "magenta", "plum", "purple"],
    "pink":   ["rose", "magenta", "fuchsia", "pink"],
    "black":  ["charcoal", "ebony", "jet black", "black"],
    "white":  ["ivory", "cream", "white"],
    "gold":   ["golden", "gold"],
    "silver": ["metallic", "silver", "grey", "gray"],
}


def load_config(limit=None):
    return json.loads((HERE / "config.json").read_text())[:limit]


def add_common_args(parser):
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None,
                        help="Use only the first N objects.")


def rand_seed():
    return int.from_bytes(os.urandom(4), "big")


def swap_color(prompt, src_color, dst_color):
    """Replace ALL src-color references (the base word and any known shade) with
    dst_color. A recovered prompt can name the color more than once (e.g. 'green
    ceramic vase ... emerald glaze'); replacing only the first leaves a
    contradictory prompt, so we replace every occurrence.

    Returns (new_prompt, list_of_matched_words_or_None).
    """
    # longer / multi-word shades first so 'royal blue' is handled before 'blue'
    cands = sorted(set(SHADES.get(src_color, []) + [src_color]),
                   key=lambda w: (-len(w.split()), -len(w)))
    matched, out = [], prompt
    for word in cands:
        new = re.sub(rf"\b{re.escape(word)}\b", dst_color, out, flags=re.IGNORECASE)
        if new != out:
            matched.append(word)
            out = new
    # collapse consecutive duplicate dst words (e.g. 'red red' from 'emerald green')
    out = re.sub(rf"(?i)\b({re.escape(dst_color)})(\s+\1\b)+", r"\1", out)
    return out, (matched or None)


def data_uri(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()
