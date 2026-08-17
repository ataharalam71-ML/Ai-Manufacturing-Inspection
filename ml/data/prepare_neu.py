"""
prepare_neu.py
--------------
Converts the NEU-DET download into the flat directory layout every training
script in ml/ expects (see docs/DATASET.md).

NEU-DET ships as:                      the training scripts want:

    NEU-DET/                               <out>/
      train/images/<class>/*.jpg              train/images/<class>_####.jpg
      validation/images/<class>/*.jpg         val/images/<class>_####.jpg
                                              test/images/<class>_####.jpg

Split policy
------------
NEU-DET's own `train` split (240 images x 6 classes) becomes the training set.
Its `validation` split (60 x 6) is halved into val and test, so model selection
and final reporting never touch the same images. Nothing from `test` is seen
during training or checkpoint selection.

    python ml/data/prepare_neu.py --src ./NEU-DET --out ./neu_dataset

Deterministic: the same --seed always produces the same split.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def discover(split_dir: Path) -> dict[str, list[Path]]:
    """Map class name -> image paths, from <split>/images/<class>/*.jpg.

    Some NEU mirrors nest one level deeper or drop the `images/` folder, so
    fall back to scanning for any directory that directly contains images.
    """
    root = split_dir / "images" if (split_dir / "images").is_dir() else split_dir
    found: dict[str, list[Path]] = {}
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(f for f in class_dir.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        if files:
            found[class_dir.name] = files
    return found


def build(src: str, out: str, seed: int = 42) -> Path:
    src_path, out_path = Path(src), Path(out)
    if not src_path.is_dir():
        raise SystemExit(f"error: source directory not found: {src_path}")

    train_src = discover(src_path / "train")
    holdout_src = discover(src_path / "validation")
    if not train_src:
        raise SystemExit(f"error: no class folders with images under {src_path / 'train'}")

    classes = sorted(train_src)
    for split in ("train", "val", "test"):
        (out_path / split / "images").mkdir(parents=True, exist_ok=True)

    import random

    manifest, counts = [], defaultdict(lambda: defaultdict(int))

    for class_name in classes:
        # NEU-DET's train split -> ours, untouched.
        assignments = [("train", p) for p in train_src[class_name]]

        # Its validation split -> halved into val (model selection) and test
        # (final reporting only). Shuffled with a fixed seed so the halves
        # aren't correlated with capture order.
        holdout = list(holdout_src.get(class_name, []))
        random.Random(seed).shuffle(holdout)
        midpoint = len(holdout) // 2
        assignments += [("val", p) for p in holdout[:midpoint]]
        assignments += [("test", p) for p in holdout[midpoint:]]

        for index, (split, source_file) in enumerate(assignments):
            # "<class>_####.jpg" -- the loaders recover the label by splitting
            # on the LAST underscore, so class names containing underscores
            # (pitted_surface, rolled-in_scale) survive the round trip.
            file_name = f"{class_name}_{index:04d}{source_file.suffix.lower()}"
            shutil.copy2(source_file, out_path / split / "images" / file_name)
            manifest.append({"split": split, "file_name": file_name,
                             "label": class_name, "source": str(source_file)})
            counts[class_name][split] += 1

    (out_path / "classes.json").write_text(json.dumps(classes, indent=2))
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"Classes ({len(classes)}): {', '.join(classes)}")
    print(f"{'class':<20}{'train':>8}{'val':>8}{'test':>8}")
    totals = defaultdict(int)
    for class_name in classes:
        row = counts[class_name]
        for split in ("train", "val", "test"):
            totals[split] += row[split]
        print(f"{class_name:<20}{row['train']:>8}{row['val']:>8}{row['test']:>8}")
    print(f"{'TOTAL':<20}{totals['train']:>8}{totals['val']:>8}{totals['test']:>8}")
    print(f"\nWrote {len(manifest)} images to {out_path.resolve()}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="./NEU-DET", help="NEU-DET download root")
    parser.add_argument("--out", default="./neu_dataset", help="output dataset root")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.src, args.out, args.seed)
