# Does the layer-order check transfer to other scrolls?

26 December 2026 · Supplement to [ATLAS-15k recto v1](https://github.com/sanhe/vesuvius-tools/tree/atlas15k-recto-v1/atlas15k-recto)

The original ink test had 269 of its 299 patches on PHerc. 139. We kept the v1 flags and Reader V4 fixed and looked outside all four original scrolls.

**Geometry.** On six further scrolls, v1 agreed with the direction between neighbouring windings on **791 of 796** patches. Only 796 of 2,866 screened patches (27.8%) qualified. All five disagreements were on PHerc. 1545. Two were outside the usual uncertainty band. Check both orders if the local winding geometry contradicts the table.

**Ink.** On three flagged patches, turning improved agreement with another model. The annotated surfaces yielded only unflagged controls. The gain on flagged patches against human annotations remains unknown.

[Check the numbers offline](#check-the-numbers-offline) · [Rebuild the geometry](#rebuild-the-geometry) · [Original test and limits](../README.md#what-the-turn-gives)

## Which way does the next winding lie?

We used [sheetwalk, scrolls-1.0.0](https://github.com/musicowololo-source/sheetwalk/tree/scrolls-1.0.0). Winding numbers increase outwards. A grid needs turning if the higher-numbered neighbour lies behind its normal. We computed this reference before joining the [v1 flags](../data/atlas15k_orientation.csv).

The last three columns count agreements with that reference under three choices. Keeping every grid and turning every grid provide the two baselines.

| PHerc. | Screened | Too little support | Possible prior overlap¹ | Used | Keep all | Turn all | Turn flagged |
|---|---:|---:|---:|---:|---:|---:|---:|
| 191 | 68 | 55 | 0 | 13 | 6 | 7 | 13 |
| 211 | 103 | 52 | 13 | 38 | 15 | 23 | 38 |
| 813 | 580 | 450 | 0 | 130 | 64 | 66 | 130 |
| 826 | 618 | 475 | 0 | 143 | 88 | 55 | 143 |
| 1203 | 812 | 477 | 0 | 335 | 186 | 149 | 335 |
| 1545 | 685 | 548 | 0 | 137 | 59 | 78 | 132 |
| **Total** | **2,866** | **2,057** | **13** | **796** | **418** | **378** | **791** |

¹ After the support check, exclude any patch whose native bounding box intersects one of the 415 earlier mesh checks on that scroll. Pad both boxes by 12 voxels on every side.

The criterion required at least two scrolls with ≥10 examples of each reference direction. On every such scroll the rule had to beat both baselines and reach ≥80% balanced accuracy (mean recall across the two directions). Five scrolls qualified. Balanced accuracy was 96.4% on 1545 and 100% on the other four. On 1545, v1 turned two grids that the winding check would keep and missed three it would turn. The five disagreements need direct inspection before changing any flag.

**Shared inputs matter.** Both procedures use the same CT. The [sheetwalk configuration](https://github.com/musicowololo-source/sheetwalk/blob/scrolls-1.0.0/sheetwalk/scrolls.json) lists an axis source on 211, 813, 826 and 1203, where v1 also uses a supplied axis. Those four account for 646/646. Without a supplied axis the result was 145/150, with only 1545 large enough for the criterion. Sheetwalk had already benchmarked winding consistency on ATLAS. This comparison checks the sign of the normal on a selected subset. The winding reconstruction can itself be wrong.

In a separate diagnostic we hid the axis files, ran the v1 axis fit with archived CT profiles and compared its signs to the file-based decisions. Agreement ranged from 80/103 on 211 to 809/812 on 1203. On 826 it was 492/618. This revisits an earlier check on shared data. In [axis.csv](axis.csv), noCT means no profile for that patch, though its normal still enters the fit. Weak means absolute fitted cosine below 0.3. These are aggregate records only.

## Reader V4 on the same nodes in both orders

We compared the published order with a compulsory turn on each grid. The rule actually turns only flagged grids. Each patch has equal weight. The two reference types stay separate.

| Reference | PHerc. | Patches | Published → turned | Paired change | Worse after turn |
|---|---|---:|---:|---:|---:|
| A · annotations | 846B | 1 control | 0.954 → 0.627 | −0.328 | 1 |
| A · annotations | 1447 | 2 controls | 0.823 → 0.434 | −0.389 | 2 |
| B · Argus V3 | 211 | 1 flagged | 0.388 → 0.583 | +0.195 | 0 |
| B · Argus V3 | 306B | 1 flagged | 0.475 → 0.739 | +0.264 | 0 |
| B · Argus V3 | 1447 | 1 flagged | 0.398 → 0.766 | +0.368 | 0 |
| B · Argus V3 | 1447 | 7 controls | 0.718 → 0.467 | −0.251 | 7 |

**A. Insufficient coverage.** We needed three distinct spatial groups per direction on each of two scrolls, a positive paired interval for flagged patches, a negative interval for forced controls and an overall gain under the rule. Before matching or scoring we corrected a ten-grid cap that could never accommodate the minimum of twelve groups. The revised cap was 24 annotated grids. Thresholds stayed fixed. All five eligible grids were controls in three spatial groups. We scored the grid with most label coverage per group. Under the rule mean AUC stayed at 0.867. Forcing a turn lowered it to 0.498.

**B. Exploratory model agreement.** Mean ROC AUC rose from 0.420 to 0.696 on the three flags. Applying the rule to all ten gave 0.629 → 0.711. All ten had prior mesh checks. Two also appear in A, so the 13 comparisons cover 11 unique grids. [Argus V3](https://huggingface.co/ruiconte/argus-v3) and [Reader V4](https://github.com/DomRusso2/reader-v4) share scan data and links to Reader V3 training. Full training-region independence is unverified. These scores cannot confirm letters.

For the seven forced controls on 1447, the 95% paired interval was −0.339 to −0.146. For the rule on all eight B patches there it was 0.000 to +0.158. Within a scroll we resampled whole groups of overlapping padded boxes 10,000 times (NumPy default generator, seed 76), dividing the sum of changes by the number of resampled patches. With just one flagged patch per scroll, there is no within-scroll interval for the flagged effect. Pixels are not independent replicates.

### Reference and selection details

- **A** uses [846B hand strokes](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/main/PHerc0846B/z11lasagna/z11_hand_strokes_v1), classes 0 and 1 only. For mesh node (i, j) use picture (1950 − 4i, 4j − 31). The annotator saw several model outputs. For [1447 w058 and w060](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces), use (4i, 4j), nonzero certainty mask and label >127. The surfaces underwent model-assisted editing.
- **B** uses the [nine segments](segments.csv) from the [open bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/) with same-scan Argus V3 maps downsampled eightfold. We took the sole listed segment on each of 211, 306B and 343, plus six earlier mesh candidates on 1447. No grid intersected the 343 segment. Rank by supported fraction then ID within each scroll and take one per scroll in rotation up to ten. [ink.csv](ink.csv) includes eligible but unscored rows with empty AUCs. Group numbers are local to each test and scroll.
- Match in native L0 XYZ. Interpolate valid mesh cells at nominal spacing ≤2.5 voxels. Require nearest distance <4 voxels for ≥40% of valid nodes and median absolute unit normal dot product ≥0.8. Retain the best label coverage per grid and reference type. Require ≥40% supported nodes, 2–98% positive and ≥100 per class after masking. For B use the pixel-centre scaling in [evaluate_turn.py](../evaluate_turn.py) and threshold above 0.5.
- Use the [pinned inputs](../reproduction/README.md) and 17 layers shifted +2 voxels, or −2 with depth and columns reversed. Restore the columns of the second prediction. Evaluate on identical grid nodes with finite reference, valid geometry and positive central CT. Rendering the reversed grid directly reproduced the stacks and masks on all 11 grids.

## Check the numbers offline

From `atlas15k-recto`, run the following with Python 3.11 or later. No downloads or weights are needed.

```sh
python check_cross_scroll.py
```

The [checker](../check_cross_scroll.py) applies the support thresholds to [all winding votes](windings.csv), joins the v1 table and prints every disagreement. It recomputes all 26 AUCs from [8-bit score histograms](counts.csv), with half credit for ties. Each row gives the counts at scores 0–255 for one order and one reference class. This verifies the arithmetic. Recreating predictions and mapping labels to grid nodes require the original data.

## Rebuild the geometry

Use the [ATLAS setup](../README.md#use-it) and extract the six [sheetwalk archives](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.0.0) under a common directory, for example `surfaces/PHerc0191/windings/w001/`. Use the original volumes listed in [rebuild_windings.py](../rebuild_windings.py). Run from `atlas15k-recto` with a new output path.

```sh
python rebuild_windings.py atlas/data surfaces rebuilt.csv
cmp rebuilt.csv cross-scroll/windings.csv
```

Every eighth grid node in each direction provides a point and normal. Use sheetwalk nodes with confidence ≥80. Find the nearest within 15 voxels and require distance to the local tangent plane <4. On each adjacent winding find the nearest node within 80 voxels. Require opposite signs, projected distances ≥8 voxels and absolute cosine ≥0.6. A vote counts as inward if the higher winding has negative projection. Require ≥20 pairs, ≥20% of sampled points and ≥80% agreement. Rebuilding the table reproduced all 2,866 rows exactly.

The [MIT licence](../../LICENSE) covers the code. Credit for the CT and derived measurements goes to Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, and the linked surface, annotation and model authors. The derived tables retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [input credits](../README.md#credits-and-licences).
