# Lamar3D | CAD-Mechanical, Clean Mesh

Lamar3D is a mesh-to-CAD system. For this application, it reconstructs CAD geometry from the official CADBench STL inputs and exports native STEP. We are applying for the CAD-Mechanical (`benchM`) Clean Mesh leaderboard. The frozen run covers the full 3,000-case Mechanical split.

## Proposed replay format

Lamar3D's output is STEP geometry. The replay script prepares CADBench's `file_id` / `generated` JSONL records, using CadQuery's `importStep` to load each frozen prediction into the variable `result`. The reader executes no reconstruction. Program tokens and operation counts from this adapter describe the loader, so we request guidance on how to report those columns.

We propose a three-case format check with compact, medium-complexity, and dense predictions. The manifest records the SHA-256 of each official input STL and its frozen predicted STEP, along with the STEP byte count. The dense case is included to test the import and meshing time budget. No prediction files or leaderboard scores are included in this draft.

## Replaying the three samples

1. Obtain the frozen predicted STEP files through a transfer method agreed with the maintainers. Save each as `<file_id>.step` in the same directory. The three filenames and hashes are in [review_manifest.json](review_manifest.json).
2. From the root of CADBench, run the command below. It verifies the files and writes the three replay records to `mesh/r1/benchM.jsonl` under a fresh output directory.
3. With the corresponding official CADBench references and evaluator environment, review those records using the CADBench evaluator and `--variable-name result`. Treat this as a three-case format check. Use all 3,000 cases, including failed outputs per the official rules, for a leaderboard score.

```sh
python tested_models/lamar3d/prepare_review.py \
  --step-dir /path/to/frozen-predictions \
  --output-dir /path/to/new-review-directory
```

This draft requests confirmation of whether CADBench can review three frozen predictions with the proposed STEP reader, and whether a complete Mechanical-only Clean Mesh entry can appear in the existing ranking. Please also confirm the evaluation time limit and whether official review requires a full rerun. See [issue #3](https://github.com/anniedoris/CADBench/issues/3).
