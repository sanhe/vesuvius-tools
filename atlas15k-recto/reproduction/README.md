# Reproducing the Reader V4 comparison

[Guide](../README.md) · [Archived scores](../data/turn_test.csv) · [Repeat scores](../data/turn_test_v4_repeat.csv) · [Reference ink shares](reference-ink.csv)

On 25 December 2026 we ran the [two evaluation commands](../README.md#repeat-the-test) from the [tested revision](https://github.com/sanhe/vesuvius-tools/tree/da74de3ff8d641118cb1ff95fb272be2b0ad9300/atlas15k-recto). Both finished on the first attempt. The original CSV includes V3, V4 and earlier test membership. The repeat CSV is the unmodified V4 output. Join by `id`.

## Check scores without running the model

From `atlas15k-recto`, run `python compare_turn.py` with NumPy installed. To check a new run, pass its output path as in `python compare_turn.py turn_test.csv`. The comparison rejects missing, duplicate or unexpected IDs, mismatched scrolls or flags, and invalid AUC values. It reports per-scroll results and returns a nonzero exit status if the group criteria fail.

We chose the following criteria before rebuilding the references. Each of the four mean AUC values must agree with the archived mean within 0.002. The paired 95% interval must be above zero for the 108 flagged patches and below zero for the 191 controls. The test pairs the two scores **within** each patch. It uses the two groups across all scrolls for the decision. Scroll-level results and the number of individual score differences over 0.0015 are descriptive.

The bootstrap draws 10,000 samples with replacement from patch differences, ordered by ID. It uses NumPy's default generator with seed 0, visiting each group and then its scrolls in sorted order. The interval spans percentiles 2.5 and 97.5. Patches from the same scroll may be correlated. The calculation does not estimate uncertainty across scrolls.

## Rebuild and score

Follow the [setup](../README.md#use-it) and [full run](../README.md#repeat-the-test) in a new checkout. The commands pin the input revisions. The SHA-256 list covers the 18 Parquet files and the Reader V4 weights. The test used the following setup.

| Input | Tested version or source |
| --- | --- |
| Python | 3.12.12 on macOS arm64, fresh virtual environment, [installed versions](python-3.12-macos-arm64.txt) |
| ATLAS-15k | [fabd0c5](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), [input checksums](inputs.sha256) |
| Reader V4 | [Checkpoint](https://huggingface.co/domenicor046/reader-v4/tree/56c942feb458384fc0c7848934f67f3c6d393aaf) matching the checksum in [inputs.sha256](inputs.sha256) |
| Villa | [61a1a0b](https://github.com/ScrollPrize/villa/tree/61a1a0bdab1d43d57ea4982777254d52e16b697d) |
| Orientation | [Fixed table](../data/atlas15k_orientation.csv), default shift of two voxels |

The repeat installed the unpinned requirements with the pip cache disabled. The versions file records what was installed on this machine. We reused local copies of the three inputs above, downloaded 309 mesh and ink files into an empty cache and streamed the CT chunks. No previous reference arrays or predictions were supplied to the evaluation commands.

| Step on an Apple M4 with one CPU worker | Wall time | Peak process memory |
| --- | ---: | ---: |
| Build references | 15 min 37 s | 3.21 GB |
| Score 299 patches in both orders | 56 min 02 s | 10.69 GB |

The directory used about 1.44 GB **in addition to** the existing ATLAS files, weights and Villa checkout. The times exclude installation and initial input downloads. Network speed and hardware affect both steps.

## Interpreting differences

Of 598 scores, 38 matched the archived CSV at four decimals. The largest absolute difference was 0.0049 on the turned grid of `PHerc0009B-x04391-y03998-z03299`. One patch changed which side scored higher. For `PHerc0009B-x05652-y04075-z02658` the gain went from +0.0021 to −0.0003.

[Reference ink shares](reference-ink.csv) compare the [archived fractions](../data/blank_test.csv) with the fraction of finite nodes above 0.5 in the rebuilt `reference.npz`, rounded to four decimals. The earlier reference arrays were unavailable for a pixel-level comparison. The differences cannot be attributed to a single cause. No new scrolls were tested. The repeat covers the orientation comparison only. It did not rebuild the release maps or test VC3D.
