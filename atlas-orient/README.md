# atlas-orient

**Half of the surface patches in [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) are mirrored. This tool finds them and exports them the right way round.** An ink model that reads a mirrored patch with the usual settings works close to chance.

## The fault

A patch is a grid of points on the written side of a papyrus sheet. A grid is mirrored when its columns run the wrong way for a reader on that side. Two things go wrong at once:

- the picture is flipped left to right, so letters come out backwards;
- the layers of a rendered stack run backwards for an ink model trained on surfaces that are the right way round.

By our measurement this holds for **7,381 of 14,678** patches at dataset revision `fabd0c5`. The dataset page does not mention it.

## What turning them changes

The reference is the published ink map from a finer scan. The plan was fixed before any score was computed. AUC per pixel, where 0.5 is chance:

| Patches | Model | As published | Turned | 95% interval of the difference |
| --- | --- | --- | --- | --- |
| 54 mirrored | Reader V4 | 0.577 | **0.748** | 0.133 to 0.213 |
| | Reader V3 | 0.566 | **0.758** | 0.151 to 0.235 |
| 91 not mirrored, as a control | Reader V4 | **0.686** | 0.491 | −0.223 to −0.166 |
| | Reader V3 | **0.724** | 0.492 | −0.264 to −0.201 |

## Use

```bash
pip install -r requirements.txt
```

Download the parquet files of ATLAS-15k into one folder. Then list the side of every patch of a scroll:

```bash
python orient_atlas.py orient ATLAS_DIR PHerc0841 PHerc0841.csv
```

The table has one row per patch: `mirrored` (0 or 1), `towards` (near 0 means unsure) and `ct`, the contrast in the scan where it was measured. With an axis file (umbilicus) in the frame of the same scan, add its path at the end. The scan is then not needed.

Export patches as `tifxyz` folders, with the mirrored ones turned:

```bash
python orient_atlas.py export ATLAS_DIR PHerc0841.csv OUT_DIR PATCH_ID [PATCH_ID ...]
```

One setting then reads all of them from the written side.

## How it works

1. The normal of each grid comes from its columns and rows. On the published segment meshes, where text reads the right way round, it points away from the scroll axis.
2. With an axis file, the side follows directly.
3. Without one, the axis is fitted to the normals of all patches and to the scan, which is darker on the open side of a sheet. Up to 200 patches are sampled from the public bucket at half resolution.

## Checks

- All 415 patches that lie on a published segment mesh agree with the direction of that mesh.
- On the nine scrolls with an axis file, the fit agrees with the file on 78 to 100 per cent of the patches. It is worst on PHerc. 211 and 826.
- `python -m unittest discover atlas-orient` runs an offline test on a made-up scroll: with an axis file, with a fitted axis, and the export.

## Limits

- On 1,162 patches the axis lies nearly sideways and the answer is unsure. Filter them with `towards`.
- PHerc. 268 and 490B rest on weak contrast in the scan.
- The axis file of PHerc. 139 belongs to the 2.399 µm scan. It needs the published transform before it fits the 9.362 µm one.
- The gain shows against a reference map, not in the amount of ink that a model draws. On 57 clear patches of PHerc. 1447 Argus V3 draws as much from the wrong side as from the right one. Do not choose the side by the stronger map.
- Reading every patch in both layer orders already recovers nearly all of the gain, but doubles the work and leaves the picture mirrored.
- The 145 scored patches lie on PHerc. 9B, 139, 814 and 841. Both models were trained on parts of the first three, and only three patches come from PHerc. 841. The reference is itself a model's map.

## Related work

The general fault is known for other surfaces: [issue 1648](https://github.com/ScrollPrize/villa/issues/1648) measured the cost of a reversed layer order, and [pull request 2629](https://github.com/ScrollPrize/villa/pull/2629) turns mirrored pieces of the HerculeX meshes with the scroll axis. We found no earlier report for ATLAS-15k.

## Credits

ATLAS-15k by Qualzz20 (MIT). Scans by the Vesuvius Challenge (CC BY-NC 4.0).
