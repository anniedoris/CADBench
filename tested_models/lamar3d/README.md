# Lamar3D | CAD-Mechanical, Clean Mesh

Lamar3D is a proprietary mesh-to-CAD system. This submission covers the full CAD-Mechanical Clean Mesh split (`benchM`, 3,000 official STL inputs) in one run (`r1`). We request review for the existing Mechanical leaderboard.

The mechanical-specialized variant was tested on all 3,000 official STL inputs. Source-geometry checks selected 251 new native output shapes before scoring. The remaining 2,749 cases keep their frozen outputs and scoring records. The same CADBench execution and metric functions evaluated the changed outputs.

The replay package includes 2,997 self-contained CadQuery Python programs, each returning a shape as `result` from an embedded native B-rep. It includes three empty rows for generation failures. CADBench can evaluate the output programs with CadQuery and the benchmark inputs. We ask that token and operation counts remain unscored because the programs replay geometry.

## Results

| CADBench metric | Prior submission | Updated submitter replay |
| --- | ---: | ---: |
| Adjusted median Aligned IoU | 0.994790 | 0.995397 |
| Adjusted median Aligned Surface IoU | 0.915650 | 0.915775 |
| Successful-only median Aligned Chamfer Distance | 0.022591 | 0.022570 |
| Valid Shape Rate | 99.70% (2,991 / 3,000) | 99.67% (2,990 / 3,000) |

See the [machine-readable scores](mesh/r1/benchM_results/benchM_metrics.json) and [3,000 per-case records](mesh/r1/benchM_results/benchM_per_case.csv). The IoU, Surface IoU, and VSR denominators retain the three generation failures and seven scoring timeouts. Independently, 2,989 outputs were valid single closed solids, up from 2,985. These are submitter-run results pending CADBench review.

## Reproducing the result

The frozen input revision is `DeCoDELab/CADBench@7cf5b3ec195228e4342cfa534d25662d36e96cbc`. The team used the CADBench execution and metric functions at `99e41a2eeb351f04611e83980f9f23cb0ca216c7`, with CadQuery 2.8.0 / OCP 7.9.3.1, seed 10, and a 30-second window starting before reference STL loading. Maintainers can run the same frozen prediction programs with the repository pipeline.

The exact `benchM.jsonl` is 2.42 GiB. The [updated archive](https://github.com/xfliuxiang/CADBench/releases/tag/lamar3d-cadbench-mechanical-20261210-specialist) contains 4 gzip parts with checksums. Download the parts and run these commands from the repository root.

```sh
assets=$(mktemp -d)
gh release download lamar3d-cadbench-mechanical-20261210-specialist \
  --repo xfliuxiang/CADBench --pattern 'benchM-part-*.jsonl.gz' --dir "$assets"
gzip -dc "$assets"/benchM-part-*.jsonl.gz > tested_models/lamar3d/mesh/r1/benchM.jsonl
shasum -a 256 tested_models/lamar3d/mesh/r1/benchM.jsonl
python scripts/run_eval_pipeline.py --model_dir tested_models/lamar3d --variable-name result --num-workers 20
```

The expected uncompressed SHA-256 is `305cc68c9464f07cbd0eaeb07c1a1afa2ff2a2742807647c7426e1ef4134618b`. The [archive manifest](review/archive-manifest.json) has per-file checksums and row counts. The [sample records](review/benchM-examples.jsonl.sample) and [prior frozen archive](https://github.com/xfliuxiang/CADBench/releases/tag/lamar3d-cadbench-mechanical-20261210) remain available for review.
