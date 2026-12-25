# ATLAS-15k, read from the right side

**Half of the surface patches in ATLAS-15k are mirrored. The tools here turn them the right way and read them for ink.**

[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) holds 14,678 surface patches of 28 Herculaneum scrolls. In 7,381 of them the columns of the grid run the wrong way for a reader on the written side. The picture is then flipped left to right, and the layers run from the back of the sheet to the front. An ink model fed with such a stack drops almost to chance, and nothing warns you.

![Reader V3 before and after the turn, on four scrolls](before_after.png)

*Each row is one mirrored patch: the scan, Reader V3 on the grid as published, Reader V3 on the turned grid, and the reference map from a finer scan. One patch per scroll, taken at the upper quartile of the result, not the best one.*

## What the turn gives

Mean pixel ROC AUC on patches with known ink. The test was written down before any score was computed.

| Patches | Model | As published | Turned | Gain, 95% interval |
| --- | --- | --- | --- | --- |
| 54 mirrored | Reader V4 | 0.577 | **0.748** | 0.133 to 0.213 |
| 54 mirrored | Reader V3 | 0.566 | **0.758** | 0.151 to 0.235 |
| 91 not mirrored, turned as a control | Reader V4 | **0.686** | 0.491 | −0.223 to −0.166 |
| 91 not mirrored, turned as a control | Reader V3 | **0.724** | 0.492 | −0.264 to −0.201 |

By scroll, Reader V3 on the mirrored patches:

| Scroll | Patches | As published | Turned |
| --- | --- | --- | --- |
| PHerc. 139 | 30 | 0.532 | 0.803 |
| PHerc. 814 | 12 | 0.554 | 0.640 |
| PHerc. 9B | 11 | 0.666 | 0.767 |
| PHerc. 841 | 1 | 0.638 | 0.733 |

Reading every stack in both layer orders and keeping the better map gets nearly the same scores, at twice the cost. The letters then still come out mirrored.

The gain shows against a reference map, not in the amount of ink that a model draws. On 57 clear patches of PHerc. 1447 Argus V3 draws as much from the wrong side as from the right one. Do not choose the side by the stronger map.

## What is here

| File | What it does |
| --- | --- |
| `data/atlas15k_orientation.csv` | The side of all 14,678 patches, with a confidence |
| `orient_atlas.py` | Finds the side of a patch, also in scrolls without an axis file, and exports turned patches as tifxyz |
| `ink_atlas.py` | Turns the patches, streams the scan and writes ink maps. No GPU and no download of a scan needed |
| `data/ink_summary.csv` | How much signal each of 4,682 patches shows, from 13 scrolls that are still open for the First Letters prize |
| [Release files](https://github.com/sanhe/vesuvius-tools/releases) `PHerc*.zip` | The ink maps of these 4,682 patches, one archive per scroll |
| `test_orient_atlas.py` | Offline test on a made-up scroll: `python -m unittest test_orient_atlas` |

## Use it

```bash
pip install -r requirements.txt
hf download Qualzz20/ATLAS-15k --repo-type dataset --local-dir atlas
hf download domenicor046/reader-v4 --local-dir reader
git clone https://github.com/ScrollPrize/villa
```

Get turned patches as tifxyz, ready for VC3D or any other tool:

```bash
python orient_atlas.py export atlas/data data/atlas15k_orientation.csv patches PHerc0841-x04090-y04200-z13238
```

Make ink maps of one scroll. `--control` also reads the layers backwards, where ink should vanish:

```bash
VILLA=villa python ink_atlas.py atlas/data data/atlas15k_orientation.csv reader/reader-v4.pth maps --scroll PHerc0257 --control
```

This takes about one second a patch on four CPU cores with AMX. The map is an 8-bit TIFF with one pixel per voxel, two per tifxyz node. A stopped run can be resumed.

On an Apple M4, three patches with one worker took a minute with the start-up and peaked at 7 GB of memory. Their ink shares matched `ink_summary.csv` to within 0.0002.

Or fix the grids in your own code. This line is the whole repair:

```python
grid = grid[:, ::-1] if mirrored[patch_id] else grid
```

## How the side is found

All published segment meshes on which text reads the right way round share one rule. In x, y, z, the vector cross(columns, rows) points away from the scroll axis. A patch that breaks the rule is mirrored.

- For nine scrolls the axis comes from the umbilicus file in the open bucket. The file of PHerc. 139 belongs to another scan and needs its transform, and the one of PHerc. 1451 needs a new scale.
- For the other 19 an axis is fitted to the grid normals and to the scan itself: the open gap in front of the written side is darker than the papyrus behind it.

**Checks.** 415 patches lie on published meshes, and all 415 agree. On the nine scrolls with a file, the fit agrees with it on 78 to 100 per cent of the patches. A rerun on another machine gave the same side on all 541 patches of PHerc. 841 and on 1,457 of 1,477 of PHerc. 1447. Of the 20 that differ, 16 were unsure in at least one run.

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

Reader V4 was run on every patch of 13 scrolls, all turned. The maps are in the [release files](https://github.com/sanhe/vesuvius-tools/releases), and `ink_atlas.py` makes them again. **We saw no row of text and confirmed no letter.** They are meant for choosing where to grow a larger surface.

A clean stroke on one patch proves nothing. We measured this on PHerc. 139, where the published ink maps show which patches are blank:

| | Patches | More than 1% of the surface above 0.6 |
| --- | --- | --- |
| Blank patches of PHerc. 139 | 181 | 36% |
| Patches with ink, four read scrolls | 145 | 49% |
| The 13 scrolls | 4,682 | 0 to 18% by scroll |

Reader V4, Reader V3 and `ink_9um` together, minus the same with the layers reversed, tell inked from blank patches with an AUC of only 0.65. The published maps may miss faint ink, so a few blank patches may not be blank.

## Limits

- The reference for the ink test is a model's map from a finer scan, not a human reading.
- Reader V3 and V4 were trained on parts of PHerc. 139, 814 and 9B. Only three of the 145 test patches come from PHerc. 841, which Reader V3 did not see.
- Reader V5 appeared on 22 December 2026. It was not tested here. It estimates the layer order by itself, but a mirrored grid still gives a mirrored picture.

## Earlier work

The general fault was known before. [Villa issue 1648](https://github.com/ScrollPrize/villa/issues/1648) shows that a wrong layer order is silent and costs more than a wrong scale. [Villa pull request 2629](https://github.com/ScrollPrize/villa/pull/2629) turns the pieces of a tifxyz the same way. [vesuvius-3d-ink](https://github.com/greenbrettmichael/vesuvius-3d-ink) tests the side of each ATLAS patch inside its own pipeline. New here are the finding for this dataset, a table that anyone can use, a method that needs no axis file, the measured effect, and the ink maps.

## Credits and licences

Patches: ATLAS-15k by Qualzz20 (MIT). Ink models: Reader V3 and V4 by Domenico Russo (MIT), `ink_9um` by the Vesuvius Challenge (MIT). Scans, meshes and reference maps: Vesuvius Challenge open data (CC BY-NC 4.0). The code here is [MIT](../LICENSE). The ink maps and their summary are derived from the scans and keep CC BY-NC 4.0.
