# Lamar3D | CAD-Mechanical, Clean Mesh

Lamar3D is a proprietary mesh-to-CAD system. This submission covers the full CAD-Mechanical Clean Mesh split (`benchM`, 3,000 official STL inputs) in one run (`r1`). We request review for the existing Mechanical leaderboard.

Lamar3D reconstructs native B-reps from the input meshes. Each of the 2,997 available outputs is packaged as a self-contained CadQuery Python program. Running it reads the embedded binary B-rep into `result`. The program needs no Lamar3D code, external STEP files, network access, or reference geometry. Three blank records preserve the IDs of generation failures. The reader's program length and operation count describe packaging, so we ask that the leaderboard leave those two columns unscored for this entry.

## Results

| CADBench metric | Submitter replay |
| --- | ---: |
| Adjusted median Aligned IoU | 0.994790 |
| Adjusted median Aligned Surface IoU | 0.915650 |
| Successful-only median Aligned Chamfer Distance | 0.022591 |
| Valid Shape Rate | 99.70% (2,991 / 3,000) |

See the [machine-readable scores](mesh/r1/benchM_results/benchM_metrics.json) and [3,000 per-case records](mesh/r1/benchM_results/benchM_per_case.csv). Three generation failures and six evaluation timeouts remain in the IoU, Surface IoU, and VSR denominators. Independently, 2,985 outputs were valid single closed solids. These are submitter-run results pending CADBench review.

## Reproducing the result

The frozen input revision is `DeCoDELab/CADBench@7cf5b3ec195228e4342cfa534d25662d36e96cbc`. We used CADBench's execution and metric functions at `99e41a2eeb351f04611e83980f9f23cb0ca216c7`, with CadQuery 2.8.0 / OCP 7.9.3.1, seed 10, and a 30-second window starting before reference STL loading. The per-case evaluation harness is the submitter's. Maintainers can replay the same frozen predictions with the repository pipeline.

The exact `benchM.jsonl` is 2.44 GiB. The [submission archive](https://github.com/xfliuxiang/CADBench/releases/tag/lamar3d-cadbench-mechanical-20261210) contains its four gzip parts with their checksums. Download the four gzip parts and run the commands below from the repository root. The glob is ordered by the zero-padded part number. The uncompressed file SHA-256 is `73cb4baae38d686a91795e29ae9ed24cbbd54a2f77c50a0931e7af7f9f6492a6`.

```sh
assets=$(mktemp -d)
gh release download lamar3d-cadbench-mechanical-20261210 \
  --repo xfliuxiang/CADBench --pattern 'benchM-part-*.jsonl.gz' --dir "$assets"
gzip -dc "$assets"/benchM-part-*.jsonl.gz > tested_models/lamar3d/mesh/r1/benchM.jsonl
shasum -a 256 tested_models/lamar3d/mesh/r1/benchM.jsonl
python scripts/run_eval_pipeline.py --model_dir tested_models/lamar3d --variable-name result --num-workers 20
```

The [archive manifest](review/archive-manifest.json) lists the checksum and case count of each part. The [three sample records](review/benchM-examples.jsonl.sample) are unchanged rows from the scored program set. Their file extension keeps this review subset outside the full evaluator scan.

The three preflight artifacts already in this branch describe an earlier STEP-path reader experiment. This entry's scores and frozen programs use the self-contained reader described above.
