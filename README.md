# Investigation of Hidden Image Overlap in the UC Merced Dataset and Its Effect on Model Confidence and Explanations

Code, data lists and results for a study of hidden ground overlap in the UC Merced Land Use dataset, and of its effect on model confidence and explanations.

UC Merced images were cut from larger aerial photographs, so two images can show the same ground. A random split can then place one in training and the other in the test set.

## Main results

- **Overlap:** 160 pairs covering at least 273 of 2,100 images (13.0%) share ground. None of 5,000 random 80/20 splits was free of overlap.
- **Later search:** a stricter search within classes, made after the experiment, found 34 further clear pairs, mostly thin strips. They would raise the totals to 194 pairs and 323 images (15.4%). The experiment and its results use the original 160 pairs.
- **Effect:** one overlapping training image raises the true-class margin on the same test image, without a clear change in accuracy.

| Network | Change in margin (logits) | 95% interval | Holm-corrected p |
|---|---|---|---|
| ResNet-50 | 0.30 | 0.11 to 0.48 | 0.002 |
| ViT-B/16 | 0.39 | 0.18 to 0.62 | 0.002 |
| MobileNetV3-Large (robustness check) | 0.79 | 0.15 to 1.36 | 0.013 |
| Swin-T (robustness check) | 0.38 | 0.25 to 0.54 | <0.001 |

The size of the effect depends partly on the class. The study does not separate shared pixels from similar scenery as the cause. The effect remains in all four networks when the seven overlap clusters that the later-found candidates could affect are left out (`verification/v8_missed_overlap_effect_output.txt`).

The overlap pairs were found automatically and screened with an AI assistant. A first check by a human reader gave only weak support, because the reader also accepted many pairs without known overlap. A stricter independent check is still needed.

## Use the corrected folds

**Use `manifests/folds_group_aware_v2.csv`.** The first version, `folds_group_aware.csv`, separates 18 to 22 of the 34 later-found pairs in each repeat. It is kept only because the experiment was run with it.

You do not need to run anything to avoid the problem in your own work:

| File | Content |
|---|---|
| `audit/tierA_shared_ground_pairs.csv` | The 160 confirmed pairs, with shift (`dx`, `dy`), correlation (`ncc`) and shared area (`overlap`, 0 to 1) |
| `audit/additional_pairs_later_search.csv` | The 34 further pairs from the later search, with shift, correlation (`r`) and shared area (`area`) |
| `manifests/folds_group_aware_v2.csv` | **For reuse.** Three repeats of five folds (`fold_rep0` to `fold_rep2`). All known overlaps, including the later ones, share a fold |
| `manifests/folds_group_aware.csv` | The folds used in the experiment |
| `manifests/groups.csv` | `clusterA`: confirmed overlap. `groupB`: confirmed or suspected relation, used for the experiment's folds |
| `manifests/SHA256SUMS.txt` | Checksums, to confirm that your copy of the images is the same |

Small, rotated or rescaled overlaps may still be missed, and the search between classes was not repeated.

## Folders

| Folder | Content |
|---|---|
| `code/` | `a*` overlap audit, `b1` AID comparison, `t*` training and analysis, `e*` error and fold-wise analysis, `c*` figures and tables |
| `audit/`, `manifests/` | Audit results, folds and the fixed run plan |
| `runs/main/` | Saved predictions of all 240 fine-tuning runs and 120 linear classifiers |
| `results/main/`, `figures/` | Result tables and 600 dpi figures |
| `verification/` | Separate scripts that recompute the results from the saved predictions, with their output |

## Reproduce

1. Install Python 3.11 and run `pip install -r requirements.txt`. Training needs an NVIDIA GPU.
2. Obtain the UC Merced Land Use dataset and place the class folders in `data/UCMerced_LandUse/Images/`, or set the environment variable `UCM_DATA` to that folder. For the AID comparison, use `data/AID/` or `AID_DATA`. The datasets are not included here.
3. Run one of these:

```
python verification/v2_results.py     # main results from the saved predictions; no images or GPU needed
python code/t3_analyze.py             # full analysis; needs the saved predictions
python code/t2_train.py               # training, about 8 hours on an RTX 3060; finished runs are skipped
```

The notebooks `01_dataset_audit_and_splits.ipynb` and `02_conference_experiment.ipynb` run the same steps in order. To train from scratch, first move `runs/main/` elsewhere.

## Dataset

Y. Yang and S. Newsam, "Bag-of-visual-words and spatial extensions for land-use classification," in *Proc. 18th ACM SIGSPATIAL Int. Conf. Adv. Geogr. Inf. Syst.*, 2010, pp. 270-279.

## Paper

A paper on this study is in preparation. Citation details will be added here.
