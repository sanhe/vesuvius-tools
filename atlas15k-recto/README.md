# ATLAS-15k, read from the right side

**Check the layer order before running an ink model.** A mirrored surface grid reverses the layers and flips the image. This tool flags 7,381 of the 14,678 grids in [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), turns the flagged grids, exports `tifxyz` surfaces and makes ink maps on a CPU. The tool fits an axis for 19 of the 28 scrolls. Treat 1,162 orientations as uncertain.

On 108 flagged patches, turning the grid raised Reader V4's mean pixel AUC from 0.563 to 0.746. Turning the other 191 patches lowered it from 0.696 to 0.500. A [fresh run on the same 299 patches](#reader-v4-repeat) reproduced both effects. The reference is another model's ink map from a finer scan.

[**26 December 2026 · Six more scrolls**](cross-scroll/README.md) — The v1 flags agreed with neighbouring winding order on 791 of 796 supported patches after exclusions, out of 2,866 screened. All five differences were on PHerc. 1545. The annotated ink check had only controls.

[Use the tool](#use-it) · [Check the scores offline](#reader-v4-repeat) · [Repeat the test](#repeat-the-test) · [Ink maps and training restrictions](#ink-on-the-turned-patches-and-how-far-to-trust-it)

![Reader V4 before and after the turn, on four scrolls](before_after.png)

*Each row is one mirrored patch of the test below: the scan, Reader V4 on the grid as published, Reader V4 on the turned grid, and the reference map from a finer scan, black where it does not reach. One patch per scroll, three quarters of the way up when sorted by the score on the turned grid. PHerc. 841 has only two such patches, and the better one is shown.*

## What the turn gives

The [original score table](data/turn_test.csv) covers all 299 patches that passed the mesh and ink criteria below on four scrolls. For each patch we measured how well each layer order ranked reference ink above background at matched grid nodes (pixel ROC AUC). The means weight each patch equally. The last column gives the 95% bootstrap interval for the mean paired difference, turned minus published.

| Patches | Model | As published | From the other side | Difference, 95% interval |
| --- | --- | --- | --- | --- |
| 108 mirrored | Reader V4 | 0.563 | **0.746** | 0.155 to 0.210 |
| 108 mirrored | Reader V3 | 0.544 | **0.771** | 0.198 to 0.256 |
| 191 not mirrored, as a control | Reader V4 | **0.696** | 0.500 | −0.216 to −0.177 |
| 191 not mirrored, as a control | Reader V3 | **0.741** | 0.498 | −0.266 to −0.219 |

The original Reader V3 scores on flagged patches vary by scroll.

| Scroll | Patches | As published | Turned |
| --- | --- | --- | --- |
| PHerc. 139 | 80 | 0.528 | 0.787 |
| PHerc. 814 | 12 | 0.557 | 0.715 |
| PHerc. 9B | 14 | 0.590 | 0.716 |
| PHerc. 841 | 2 | 0.747 | 0.835 |

**The 299-patch test was designed after we knew the results of an earlier test on 145 patches.** On the earlier 54 flagged patches, mean AUC rose from 0.577 to 0.748 for Reader V4 and from 0.566 to 0.758 for Reader V3. It fell on the 91 controls. The two tests used different rules.

| | First test | Second test, shown above |
| --- | --- | --- |
| Nodes of a patch that lie on the mesh | More than 60% | At least 40%, within 4 voxels |
| Share of ink in the reference | More than 3% | 2 to 98% |
| Reference on PHerc. 139 | Map of the 1.129 µm scan | Map of the 2.399 µm scan, which shows more ink |
| Ink and blank in the reference | Above 0.5 and below 0.25; what lies between was left out | Above 0.5 and all the rest |
| Layers read | Centred on the surface | Moved 2 voxels to the gap |

The gain also appears on 57 mirrored patches absent from the first test (`in_first_test` is 0 in `data/turn_test.csv`). On these, Reader V4 goes from 0.544 to 0.722 and Reader V3 from 0.518 to 0.751. These patches were scored under the second rules only, so they cannot isolate the effect of changing the rules.

PHerc. 139 contributes 269 of the 299 test patches and 52 of the 57 new mirrored patches. On all 28 mirrored patches outside PHerc. 139, V4 rises from 0.604 to 0.703 and V3 from 0.587 to 0.724. The intervals above describe variation across patches. They do not measure uncertainty across scrolls.

Choose the side using geometry. On 57 clear patches of PHerc. 1447, Argus V3 drew about as much ink from either side. The amount of predicted ink alone is a poor guide to orientation.

## Reader V4 repeat

On 25 December 2026 we installed the requirements in a fresh Python environment, rebuilt the references and ran Reader V4 on both sides of each patch. All 299 IDs, source scrolls and orientation flags matched. The [repeat CSV](data/turn_test_v4_repeat.csv) contains all 598 new scores. This repeat covered Reader V4 only.

| Patches | Original V4, published → turned | Repeat V4, published → turned | Repeat change (95% interval) |
| --- | --- | --- | --- |
| 108 flagged | 0.563365 → 0.745569 | 0.563506 → 0.745583 | +0.182 (+0.155 to +0.209) |
| 191 controls | 0.696483 → 0.499917 | 0.696665 → 0.499871 | −0.197 (−0.217 to −0.178) |

**The group means repeated within 0.00019.** Two means cross a rounding boundary at three decimals. Before the run we required all four means to agree within 0.002, with the paired 95% interval above zero for the flagged group and below zero for controls. Both criteria passed. We resampled patches 10,000 times with seed 0. This checks repeatability on the same data. PHerc. 139 supplied 269 of the 299 patches.

**Individual scores varied.** The median absolute difference was 0.0005 and the largest was 0.0049. For 52 scores across 47 patches the difference exceeded 0.0015, the upper bound observed in an earlier five-patch check. The direction agreed on 298 patches. One near-tie on PHerc. 9B changed from +0.0021 to −0.0003. [Reference ink shares](reproduction/reference-ink.csv) differed on 117 patches by at most 0.0003 at four decimals. We could not compare the earlier reference arrays pixel by pixel or isolate the cause of the differences.

To check the two included score tables offline, run this from `atlas15k-recto` with Python and NumPy installed. It takes no scans or weights.

```bash
python compare_turn.py
```

[Environment, inputs and timing](reproduction/README.md) · [Rebuild the references and score both sides](#repeat-the-test)

## What is here

| File | What it does |
| --- | --- |
| [data/atlas15k_orientation.csv](data/atlas15k_orientation.csv) | Estimated side of all 14,678 patches and cosine to the axis |
| `orient_atlas.py` | Finds the side of a patch, also in scrolls without an axis file, and exports turned patches as tifxyz |
| `ink_atlas.py` | Turns the patches, streams the scan and writes ink maps. No GPU and no download of a scan needed |
| `evaluate_turn.py`, [original scores](data/turn_test.csv) | Build references and evaluate both layer orders |
| `compare_turn.py`, [repeat scores](data/turn_test_v4_repeat.csv) | Check all 299 Reader V4 pairs against the original scores |
| [data/blank_test.csv](data/blank_test.csv) | Ink shares in the reference map and in Reader V4 for the 109 controls and 299 test patches below |
| [data/ink_summary.csv](data/ink_summary.csv) | How much signal each of 4,682 patches shows, from 13 scrolls in which no text has been read |
| [Release files](https://github.com/sanhe/vesuvius-tools/releases) `PHerc*.zip` | One ZIP per scroll, with [SHA-256 checksums](data/maps.sha256) |
| `test_orient_atlas.py`, `test_compare_turn.py` | Offline tests on a simulated scroll and the two score tables |

## Use it

Run these commands from `atlas15k-recto` with Python 3.11 or later. This example uses a POSIX shell. The offline tests need no data downloads.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover
```

Download the patch grids to export surfaces. For ink maps and the full test, also download Reader V4 and check out the tested version of Villa.

```bash
hf download Qualzz20/ATLAS-15k --repo-type dataset --revision fabd0c5496d5584a5f4c5783ee60d471198e182f --local-dir atlas
hf download domenicor046/reader-v4 reader-v4.pth --revision 56c942feb458384fc0c7848934f67f3c6d393aaf --local-dir reader
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa
git -C villa sparse-checkout set vesuvius/src
git -C villa checkout --detach 61a1a0bdab1d43d57ea4982777254d52e16b697d
shasum -a 256 -c reproduction/inputs.sha256
```

**Use the orientation table only with ATLAS-15k revision `fabd0c5`.** Applying it to a corrected grid would reverse the fix.

### Export a surface

This example turns a flagged PHerc. 841 patch and writes a tifxyz directory. Check for `"turned": true` in its `meta.json`.

```bash
python orient_atlas.py export atlas/data data/atlas15k_orientation.csv patches PHerc0841-x04090-y04200-z13238
```

**Render the exported surfaces in VC3D with `--flip-normals`.** The normal points away from the scroll axis. With this flag the layers run from the papyrus to the gap, as in the published renders and in `ink_atlas.py`.

```bash
vc_render_tifxyz --volume SCAN --segmentation patches/PHerc0841-x04090-y04200-z13238.tifxyz \
  --tif-output layers --scale 1 --group-idx 0 --num-slices 17 --flip-normals
```

`SCAN` is the scan of the patch, named under `scan` in its `meta.json`, without the `/0` at the end. We read this from the VC3D source and its tutorial, and did not run the command.

### Make ink maps

For a comparison, `--control` also reads the layers in reverse. A model can still produce a signal in that order.

```bash
VILLA=villa python ink_atlas.py atlas/data data/atlas15k_orientation.csv reader/reader-v4.pth maps --scroll PHerc0257 --control
```

The map is an 8-bit TIFF with one pixel per voxel, two per tifxyz node. A folder holds the maps of one model, shift and table of sides. If a patch fails, the tool reports its ID, finishes the other patches and exits with status 1. Run the same command again to retry missing maps. Finished maps are skipped, so you can also add `--control` later.

One worker is the default. **A single worker can exceed 10 GB of memory.** On an Apple M4 one peaked at 7.4 GB after a single patch and at 9.6 GB after ten patches of different sizes. There, ten patches with `--control` took 159 seconds. With `--workers 4` on four CPU cores with AMX we measured about one second per patch. Memory use was not measured there. Four patches with 2 to 3% of ink, read on the M4, matched `ink_summary.csv` to within 0.0005.

### Repeat the test

Use an empty `segments/` cache for a fresh reference build. The first step downloads about 200 MB of meshes and ink maps. The second streams CT data and reads each patch in both orders. The last checks your new CSV against the original Reader V4 scores.

```bash
python evaluate_turn.py reference atlas/data reference.npz
VILLA=villa python evaluate_turn.py score atlas/data data/atlas15k_orientation.csv reference.npz turn_test.csv reader/reader-v4.pth
python compare_turn.py turn_test.csv
```

Run the commands in sequence and stop if any fails. The `score` command replaces `turn_test.csv` and prints the means only when every reference patch has a score. A failed run can leave an older complete CSV in place. If a patch fails or is missing, the command exits with status 1 and saves any successful rows in `turn_test.csv.partial`. If no patch scores, it writes no CSV.

On an Apple M4 the full repeat took 15 min 37 s for references and 56 min 02 s for scoring with one CPU worker. Peak process memory was 10.69 GB. Allow additional time and storage for the initial downloads. [Measured setup and limits](reproduction/README.md).

### Use the table in your own code

Read the `mirrored` column as a boolean (`row["mirrored"] == "1"`). A nonempty string such as `"0"` would otherwise count as true. Reverse columns before computing normals.

```python
grid = grid[:, ::-1] if mirrored[patch_id] else grid
```

## How the side is found

On the published segment meshes we checked, the vector `cross(columns, rows)` in x, y, z coordinates points away from the scroll axis when the text reads the right way round. The tool flags a grid as mirrored if the vector points towards the axis.

- For nine scrolls the axis comes from the umbilicus file in the open bucket. The file of PHerc. 139 belongs to another scan and needs its transform, and the one of PHerc. 1451 needs a new scale.
- For the other 19 an axis is fitted to the grid normals and to the scan itself: the open gap in front of the written side is darker than the papyrus behind it.

**Checks.** All 415 mesh matches recorded in the orientation table agree with its direction estimates. On the nine scrolls with a file, the fit agrees with it on 78 to 100 per cent of the patches. A rerun on another machine gave the same side on all 541 patches of PHerc. 841 and on 1,457 of 1,477 of PHerc. 1447. Of the 20 that differ, 16 were unsure in at least one run.

**Weak spots.** In the table, 1,162 patches have `abs(towards) < 0.3`. Five more round to exactly 0.300 in absolute value. Read both orders near this boundary. PHerc. 268 and 490B rest on weak scan contrast.

| Scroll | Patches | Mirrored | Unsure | Axis | | Scroll | Patches | Mirrored | Unsure | Axis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9B | 189 | 98% | 0 | fitted | | 490A | 9 | 11% | 0 | fitted |
| 125 | 1,038 | 56% | 146 | file | | 490B | 38 | 3% | 3 | fitted |
| 139 | 1,178 | 36% | 2 | file | | 800 | 2,022 | 59% | 41 | file |
| 175A | 1,323 | 38% | 60 | fitted | | 813 | 580 | 61% | 50 | file |
| 175B | 101 | 33% | 2 | fitted | | 814 | 614 | 63% | 54 | fitted |
| 191 | 68 | 54% | 0 | fitted | | 826 | 618 | 50% | 178 | file |
| 211 | 103 | 53% | 28 | file | | 841 | 541 | 42% | 5 | fitted |
| 257 | 44 | 45% | 10 | fitted | | 846A | 581 | 28% | 71 | fitted |
| 268 | 22 | 0% | 0 | fitted | | 846B | 504 | 58% | 68 | fitted |
| 306B | 1,131 | 55% | 85 | fitted | | 1203 | 812 | 47% | 5 | file |
| 343 | 67 | 13% | 4 | fitted | | 1218 | 739 | 58% | 130 | fitted |
| 358 | 86 | 21% | 2 | file | | 1447 | 1,477 | 51% | 90 | fitted |
| 483A | 75 | 63% | 9 | fitted | | 1451 | 6 | 100% | 0 | file |
| 483B | 27 | 70% | 0 | fitted | | 1545 | 685 | 50% | 119 | fitted |

## Ink on the turned patches, and how far to trust it

Reader V4 was run on every patch of 13 scrolls after correcting the flagged grids. `ink_atlas.py` can rebuild the maps. See [releases](https://github.com/sanhe/vesuvius-tools/releases) for the ZIPs. To verify all 13, save [maps.sha256](data/maps.sha256) beside them and run `shasum -a 256 -c maps.sha256` there. **In these 4,682 maps we saw no row of text and confirmed no letter.** They are meant for choosing where to grow a larger surface. Seven of the 13 scrolls, with 3,109 of the maps, are in the set of the 2027 Grand Prize: PHerc. 125, 191, 257, 268, 813, 826 and 1218.

**Exclude the 929 maps marked `3DINK_PRIZE_ALLOWED=0` from training for the [3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize).** The [summary](data/ink_summary.csv) copies the surface flag from ATLAS-15k. Check the surrounding layers even when the flag is 1. The same physical regions are reserved across reconstructions and resolutions.

A stroke on one patch is weak evidence. For a control, we took 109 patches of PHerc. 139 where the reference map from the 2.399 µm scan marked less than 2% of the patch as ink. It marked some ink on 85 of them. Reader V4 also passed the threshold on two of the 24 whose reference ink fraction rounds to zero in the table. The 14% below measures how often Reader V4 passed the threshold on these controls. It cannot tell us the false positive rate on blank papyrus.

| Group | Patches | Reader V4 above 0.6 on more than 1% of the surface |
| --- | --- | --- |
| PHerc. 139 controls, less than 2% reference ink | 109 | 15 of 109 (14%), 95% interval 9 to 21% |
| Four read scrolls, 2 to 98% reference ink | 299 | 139 of 299 (46%) |
| The 13 scrolls | 4,682 | 0 to 18% by scroll |

On PHerc. 139, the share of the surface above 0.6 distinguishes the test patches from the controls with an AUC of 0.70. The highest rates among the 13 scrolls, 18% on PHerc. 813 and 15% on PHerc. 826, lie within the interval for the controls.

In `ink_summary.csv`, `share_above_0.6` is the fraction of pixels above 153 in the 8-bit map. `p97` is the 97th percentile divided by 255. Both use only pixels where the CT value at the unshifted surface is above zero.

## Limits

- The reference for the ink test is a model’s map from a finer scan. AUC measures agreement with that map. It cannot confirm letters.
- Reader V3 and V4 were trained on parts of PHerc. 139, 814 and 9B. Only four of the 299 test patches come from PHerc. 841, which Reader V3 did not see.
- Reader V5 appeared on 22 December 2026. It was not tested here. It estimates the layer order by itself, but a mirrored grid still gives a mirrored picture.

## Earlier work

The general fault was known before. [Villa issue 1648](https://github.com/ScrollPrize/villa/issues/1648) shows that a wrong layer order is silent and costs more than a wrong scale. [Villa pull request 2629](https://github.com/ScrollPrize/villa/pull/2629) turns the pieces of a tifxyz the same way. [vesuvius-3d-ink](https://github.com/greenbrettmichael/vesuvius-3d-ink) tests the side of each ATLAS patch inside its own pipeline. New here are the finding for this dataset, a table that anyone can use, a method that needs no axis file, the measured effect, and the ink maps.

## Credits and licences

[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Qualzz20 supplies the grids (MIT). Ink models include [Reader V3](https://github.com/DomRusso2/reader-v3) and [Reader V4](https://github.com/DomRusso2/reader-v4) by Domenico Russo (MIT) and `ink_9um` by the Vesuvius Challenge (MIT).

Scans, meshes and reference maps come from Giorgio Angelotti et al., [*Vesuvius Challenge – CT Scans of Herculaneum Papyri*](https://scrollprize.org/data#how-to-cite), Vesuvius Challenge. We resampled the scans on oriented grids and ran ink detection to produce the maps. The code is [MIT](../LICENSE). The derived ink maps and their summary retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
