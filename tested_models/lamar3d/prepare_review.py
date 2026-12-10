"""Stage the three frozen Lamar3D STEP predictions for format review."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    manifest_path = Path(__file__).with_name("review_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    for sample in manifest["samples"]:
        file_id = sample["file_id"]
        step = (args.step_dir / f"{file_id}.step").resolve()
        try:
            with step.open("rb") as source:
                digest = hashlib.sha256()
                total_bytes = 0
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    total_bytes += len(chunk)
        except OSError as error:
            parser.error(f"{file_id}: {error}")
        if total_bytes != sample["step_bytes"] or digest.hexdigest() != sample["step_sha256"]:
            parser.error(f"{file_id}: STEP size or SHA-256 differs from the frozen manifest")
        records.append(
            {
                "file_id": file_id,
                "generated": f"import cadquery as cq\nresult = cq.importers.importStep({str(step)!r})\n",
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    run_dir = args.output_dir / "mesh" / "r1"
    run_dir.mkdir(parents=True)
    with (run_dir / "benchM.jsonl").open("x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
