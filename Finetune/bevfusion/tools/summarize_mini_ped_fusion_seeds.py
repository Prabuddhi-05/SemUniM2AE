"""Summarize the full nuScenes mini validation logs from deterministic fusion runs.

Run from Finetune/bevfusion:
    python tools/summarize_mini_ped_fusion_seeds.py check
    python tools/summarize_mini_ped_fusion_seeds.py all
"""

import argparse
import re
import statistics
from pathlib import Path


METHODS = ("original", "semantic_masking", "decoder_semantic", "post_mmim_semantic")


def result_paths(mode, root, selection):
    if mode == "check":
        specs = [("post_mmim_semantic", 0, "repeat1"),
                 ("post_mmim_semantic", 0, "repeat2")]
    else:
        specs = [(method, seed, "main") for method in METHODS
                 for seed in (0, 1, 2)]
    for method, seed, repeat in specs:
        run = root / "runs" / (
            "mini_ped_all_%s_fusion_e200_det_seed%d_%s" % (method, seed, repeat))
        yield method, seed, repeat, run / ("fullval_%s.log" % selection)


def parse_log(path):
    text = path.read_text(errors="replace")
    pedestrian = re.findall(r"^pedestrian\s+([^\n]+)$", text, flags=re.MULTILINE)
    if not pedestrian:
        raise ValueError("Pedestrian metrics missing: %s" % path)
    values = pedestrian[-1].split()
    if len(values) != 6:
        raise ValueError("Expected AP, ATE, ASE, AOE, AVE, AAE: %s" % path)
    return [float(value) for value in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "all"))
    parser.add_argument("--selection", choices=("selected", "epoch10"),
                        default="selected")
    args = parser.parse_args()

    root = Path.cwd()
    rows = []
    print("method\tseed\trepeat\tAP\tATE\tASE\tAOE\tAVE\tAAE")
    for method, seed, repeat, path in result_paths(args.mode, root, args.selection):
        if not path.is_file():
            print("MISSING\t%s" % path)
            continue
        values = parse_log(path)
        rows.append((method, seed, repeat, values))
        print("%s\t%d\t%s\t%s" % (
            method, seed, repeat, "\t".join("%.4f" % value for value in values)))

    print("\nPedestrian AP by method (%s checkpoint):" % args.selection)
    for method in METHODS:
        aps = [values[0] for row_method, _, _, values in rows
               if row_method == method]
        if not aps:
            continue
        mean = statistics.mean(aps)
        sd = statistics.stdev(aps) if len(aps) > 1 else float("nan")
        spread = max(aps) - min(aps)
        print("%s: n=%d mean=%.4f sd=%.4f range=%.4f" % (
            method, len(aps), mean, sd, spread))


if __name__ == "__main__":
    main()
