# Vesuvius tools

Tools for the [Vesuvius Challenge](https://scrollprize.org) to read Herculaneum scrolls from X-ray scans.

## [ATLAS-15k, read from the right side](atlas15k-recto/README.md)

A mirrored surface grid reverses the order of the layers seen by an ink model. `atlas15k-recto` estimates the orientation of all 14,678 patches in ATLAS-15k revision `fabd0c5`, exports corrected `tifxyz` surfaces and produces ink maps on a CPU.

On a repeat of the 299-patch test, turning the 108 flagged grids raised mean Reader V4 AUC from 0.564 to 0.746. Turning the 191 controls lowered it from 0.697 to 0.500. AUC measures agreement with model maps from finer scans. The 4,682 maps for 13 other scrolls are for choosing areas to investigate. No letters were confirmed in those maps.

- [Install and export a patch](atlas15k-recto/README.md#use-it)
- [Compare the two runs offline](atlas15k-recto/README.md#reader-v4-repeat)
- [Check layer order on six more scrolls · 26 December 2026](atlas15k-recto/cross-scroll/README.md)
- [Rebuild the references and rerun Reader V4](atlas15k-recto/README.md#repeat-the-test)
- [Find the ink maps and check training restrictions](atlas15k-recto/README.md#ink-on-the-turned-patches-and-how-far-to-trust-it)

The code uses the [MIT licence](LICENSE). See [data credits and licences](atlas15k-recto/README.md#credits-and-licences) for the inputs and derived maps.
