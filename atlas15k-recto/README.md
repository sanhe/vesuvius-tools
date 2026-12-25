# ATLAS-15k, read from the right side

**The orientation test flags about half the patches in ATLAS-15k as mirrored. The tools here turn the flagged grids and read them for ink.**

[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) holds 14,678 surface patches of 28 Herculaneum scrolls. The estimated direction is reversed on 7,381 grids. Of all 14,678 estimates, 1,162 are uncertain. The picture is then flipped left to right, and the layers run from the back of the sheet to the front. In the test below, Reader V3 and V4 performed close to chance on average on these stacks.

![Reader V4 before and after the turn, on four scrolls](before_after.png)

*Each row is one mirrored patch of the test below: the scan, Reader V4 on the grid as published, Reader V4 on the turned grid, and the reference map from a finer scan, black where it does not reach. One patch per scroll, three quarters of the way up when sorted by the score on the turned grid. PHerc. 841 has only two such patches, and the better one is shown.*

## What the turn gives

Mean pixel ROC AUC on all 299 patches that lie on a published segment and have ink there. `evaluate_turn.py` repeats the test, and `data/turn_test.csv` has the score of every patch.

| Patches | Model | As published | From the other side | Difference, 95% interval |
| --- | --- | --- | --- | --- |
| 108 mirrored | Reader V4 | 0.563 | **0.746** | 0.155 to 0.210 |
| 108 mirrored | Reader V3 | 0.544 | **0.771** | 0.198 to 0.256 |
| 191 not mirrored, as a control | Reader V4 | **0.696** | 0.500 | −0.216 to −0.177 |
| 191 not mirrored, as a control | Reader V3 | **0.741** | 0.498 | −0.266 to −0.219 |

By scroll, Reader V3 on the mirrored patches:

| Scroll | Patches | As published | Turned |
| --- | --- | --- | --- |
| PHerc. 139 | 80 | 0.528 | 0.787 |
| PHerc. 814 | 12 | 0.557 | 0.715 |
| PHerc. 9B | 14 | 0.590 | 0.716 |
| PHerc. 841 | 2 | 0.747 | 0.835 |

**This is a second test, and its rules were written after the scores of the first were known.** The first, on 54 mirrored and 91 other patches, gave 0.577 to 0.748 for Reader V4 and 0.566 to 0.758 for Reader V3, and the same fall on the control. These rules changed:

| | First test | Second test, shown above |
| --- | --- | --- |
| Nodes of a patch that lie on the mesh | More than 60% | At least 40%, within 4 voxels |
| Share of ink in the reference | More than 3% | 2 to 98% |
| Reference on PHerc. 139 | Map of the 1.129 µm scan | Map of the 2.399 µm scan, which shows more ink |
| Ink and blank in the reference | Above 0.5 and below 0.25; what lies between was left out | Above 0.5 and all the rest |
| Layers read | Centred on the surface | Moved 2 voxels to the gap |

The gain also appears on 57 mirrored patches absent from the first test (`in_first_test` is 0 in `data/turn_test.csv`). On these, Reader V4 goes from 0.544 to 0.722 and Reader V3 from 0.518 to 0.751. These patches were scored under the second rules only, so they cannot isolate the effect of changing the rules.

PHerc. 139 contributes 269 of the 299 test patches and 52 of the 57 new mirrored patches. On all 28 mirrored patches outside PHerc. 139, V4 rises from 0.604 to 0.703 and V3 from 0.587 to 0.724. The intervals above describe variation across patches. They do not measure uncertainty across scrolls.

Reading every stack in both layer orders and keeping the better map gets nearly the same scores, at twice the cost. The letters then still come out mirrored.

The gain shows against a reference map, not in the amount of ink that a model draws. On 57 clear patches of PHerc. 1447 Argus V3 draws as much from the wrong side as from the right one. Do not choose the side by the stronger map.

## What is here

| File | What it does |
| --- | --- |
| `data/atlas15k_orientation.csv` | The side of all 14,678 patches, with a confidence |
| `orient_atlas.py` | Finds the side of a patch, also in scrolls without an axis file, and exports turned patches as tifxyz |
| `ink_atlas.py` | Turns the patches, streams the scan and writes ink maps. No GPU and no download of a scan needed |
| `evaluate_turn.py`, `data/turn_test.csv` | The test above: the code, and its scores for each of the 299 patches |
| `data/blank_test.csv` | Ink shares in the reference map and in Reader V4 for the 109 controls and 299 test patches below |
| `data/ink_summary.csv` | How much signal each of 4,682 patches shows, from 13 scrolls in which no text has been read |
| [Release files](https://github.com/sanhe/vesuvius-tools/releases) `PHerc*.zip` | Planned archives of these 4,682 maps, one per scroll |
| `test_orient_atlas.py` | Offline test on a made-up scroll: `python -m unittest test_orient_atlas` |

## Use it

Run the commands below from `atlas15k-recto` with Python 3.11 or later.

```bash
pip install -r requirements.txt
hf download Qualzz20/ATLAS-15k --repo-type dataset --revision fabd0c5496d5584a5f4c5783ee60d471198e182f --local-dir atlas
hf download domenicor046/reader-v4 --local-dir reader
git clone https://github.com/ScrollPrize/villa
```

**The table of sides belongs to this revision of ATLAS-15k,** `fabd0c5` of 7 December 2026. If the grids are corrected in a later one, the table would turn good grids the wrong way. Do not use it there.

Get turned patches as tifxyz, ready for VC3D or any other tool:

```bash
python orient_atlas.py export atlas/data data/atlas15k_orientation.csv patches PHerc0841-x04090-y04200-z13238
```

**Render them in VC3D with `--flip-normals`.** The normal of a tifxyz points away from the scroll axis there, so without the flag the layers run from the gap into the papyrus, and an ink model gets them backwards again. With it they run from the papyrus to the gap, as in the published renders and in `ink_atlas.py`:

```bash
vc_render_tifxyz --volume SCAN --segmentation patches/PHerc0841-x04090-y04200-z13238.tifxyz \
  --tif-output layers --scale 1 --group-idx 0 --num-slices 17 --flip-normals
```

`SCAN` is the scan of the patch, named under `scan` in its `meta.json`, without the `/0` at the end. We read this from the VC3D source and its tutorial, and did not run the command.

Make ink maps of one scroll. `--control` also reads the layers backwards, where ink should vanish:

```bash
VILLA=villa python ink_atlas.py atlas/data data/atlas15k_orientation.csv reader/reader-v4.pth maps --scroll PHerc0257 --control
```

The map is an 8-bit TIFF with one pixel per voxel, two per tifxyz node. A folder holds the maps of one model, shift and table of sides. If a patch fails, the tool reports its ID, finishes the other patches and exits with status 1. Run the same command again to retry missing maps. Finished maps are skipped, so you can also add `--control` later.

One worker is the default. **A worker can need 10 GB of memory:** on an Apple M4 one peaked at 7.4 GB after a single patch and at 9.6 GB after ten patches of all sizes. There, ten patches with `--control` took 159 seconds. With `--workers 4` on four CPU cores with AMX a patch takes about one second; the memory was not measured there. Four patches with 2 to 3% of ink, read on the M4, matched `ink_summary.csv` to within 0.0005.

Repeat the test. The first step downloads 200 MB of meshes and maps and takes about 20 minutes:

```bash
python evaluate_turn.py reference atlas/data reference.npz
VILLA=villa python evaluate_turn.py score atlas/data data/atlas15k_orientation.csv reference.npz turn_test.csv reader/reader-v4.pth
```

The `score` command replaces `turn_test.csv` and prints the means only when every reference patch has a score. If a patch fails or is missing, the command exits with status 1 and saves any successful rows in `turn_test.csv.partial`. If no patch scores, it writes no CSV.

On an Apple M4, five patches took 84 seconds with one worker. Their scores matched `data/turn_test.csv` to within 0.0015.

Or fix the grids in your own code. This line is the whole repair:

```python
grid = grid[:, ::-1] if mirrored[patch_id] else grid
```

## How the side is found

All published segment meshes on which text reads the right way round share one rule. In x, y, z, the vector cross(columns, rows) points away from the scroll axis. A patch that breaks the rule is mirrored.

- For nine scrolls the axis comes from the umbilicus file in the open bucket. The file of PHerc. 139 belongs to another scan and needs its transform, and the one of PHerc. 1451 needs a new scale.
- For the other 19 an axis is fitted to the grid normals and to the scan itself: the open gap in front of the written side is darker than the papyrus behind it.

**Checks.** The 415 mesh matches recorded in the orientation table agree with its direction estimates. A second run reported agreement on 451 matches. Its individual matches are unavailable for verification. On the nine scrolls with a file, the fit agrees with it on 78 to 100 per cent of the patches. A rerun on another machine gave the same side on all 541 patches of PHerc. 841 and on 1,457 of 1,477 of PHerc. 1447. Of the 20 that differ, 16 were unsure in at least one run.

**Weak spots.** On 1,162 patches the axis lies nearly sideways, so the side is unsure: `towards` is between −0.3 and 0.3. For these, read both orders. PHerc. 268 and 490B rest on weak scan contrast.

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

Reader V4 was run on every patch of 13 scrolls, all turned. `ink_atlas.py` can rebuild the maps. Check the [releases](https://github.com/sanhe/vesuvius-tools/releases) for available archives. **In these 4,682 maps we saw no row of text and confirmed no letter.** They are meant for choosing where to grow a larger surface. Seven of the 13 scrolls, with 3,109 of the maps, are in the set of the 2027 Grand Prize: PHerc. 125, 191, 257, 268, 813, 826 and 1218.

**Do not train on all of these maps if you enter the 3D Ink Detection Prize.** 929 of them lie in the part of the seven scrolls that the prize keeps for its evaluation, and no data from there may be used in training. In `ink_summary.csv` they have 0 under `3DINK_PRIZE_ALLOWED`, a flag copied from ATLAS-15k. It covers the surface of a patch; check the layers around it yourself. The [rules of the prize](https://scrollprize.org/prizes#3d-ink-detection-prize) decide.

A stroke on one patch is weak evidence. For a control, we took 109 patches of PHerc. 139 where the reference map from the 2.399 µm scan marked less than 2% of the patch as ink. It marked some ink on 85 of them. Reader V4 also passed the threshold on two of the 24 whose reference ink fraction rounds to zero in the table. The 14% below measures how often Reader V4 passed the threshold on these controls. It cannot tell us the false positive rate on blank papyrus.

| Group | Patches | Reader V4 above 0.6 on more than 1% of the surface |
| --- | --- | --- |
| PHerc. 139 controls, less than 2% reference ink | 109 | 15 of 109 (14%), 95% interval 9 to 21% |
| Four read scrolls, 2 to 98% reference ink | 299 | 139 of 299 (46%) |
| The 13 scrolls | 4,682 | 0 to 18% by scroll |

On PHerc. 139, the share of the surface above 0.6 distinguishes the test patches from the controls with an AUC of 0.70. The highest rates among the 13 scrolls, 18% on PHerc. 813 and 15% on PHerc. 826, lie within the interval for the controls.

In `ink_summary.csv`, `share_above_0.6` is the fraction of pixels above 153 in the 8-bit map. `p97` is the 97th percentile divided by 255. Both use only pixels where the CT value at the unshifted surface is above zero.

## Limits

- The reference for the ink test is a model's map from a finer scan, not a human reading.
- Reader V3 and V4 were trained on parts of PHerc. 139, 814 and 9B. Only four of the 299 test patches come from PHerc. 841, which Reader V3 did not see.
- Reader V5 appeared on 22 December 2026. It was not tested here. It estimates the layer order by itself, but a mirrored grid still gives a mirrored picture.

## Earlier work

The general fault was known before. [Villa issue 1648](https://github.com/ScrollPrize/villa/issues/1648) shows that a wrong layer order is silent and costs more than a wrong scale. [Villa pull request 2629](https://github.com/ScrollPrize/villa/pull/2629) turns the pieces of a tifxyz the same way. [vesuvius-3d-ink](https://github.com/greenbrettmichael/vesuvius-3d-ink) tests the side of each ATLAS patch inside its own pipeline. New here are the finding for this dataset, a table that anyone can use, a method that needs no axis file, the measured effect, and the ink maps.

## Credits and licences

Patches: ATLAS-15k by Qualzz20 (MIT). Ink models: Reader V3 and V4 by Domenico Russo (MIT), `ink_9um` by the Vesuvius Challenge (MIT). Scans, meshes and reference maps: Vesuvius Challenge open data (CC BY-NC 4.0). The code here is [MIT](../LICENSE). The ink maps and their summary are derived from the scans and keep CC BY-NC 4.0.
