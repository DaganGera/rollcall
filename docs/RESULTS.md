# Full results

Written by `tools/build_results.py` from the files in `outputs/`. Test recordists, photographers and sites never appear in training.

## What the finished predictor does with each kind of input

| Input | n | Names a species | Says unfamiliar | Says unsure | Says no animal | Best guess right | Right when it names one |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sound: known species | 344 | 69.5% | 9.6% | 20.9% | 0.0% | 88.1% | 99.6% |
| sound: known species in rain, wind, engines | 344 | 66.6% | 10.5% | 21.8% | 1.2% | 86.6% | 100.0% |
| sound: strangers | 223 | 2.7% | 64.6% | 32.7% | 0.0% |  |  |
| sound: no animal | 176 | 0.0% | 4.0% | 2.8% | 93.2% |  |  |
| photo: known species, clean | 964 | 91.4% | 1.6% | 6.7% | 0.3% | 96.2% | 99.7% |
| photo: known species, night | 964 | 60.4% | 12.4% | 25.6% | 1.6% | 76.9% | 96.4% |
| photo: known species, blur | 964 | 76.3% | 8.4% | 14.9% | 0.3% | 88.4% | 98.1% |
| photo: known species, blocked | 964 | 72.7% | 10.6% | 15.1% | 1.6% | 86.3% | 98.7% |
| photo: strangers | 1281 | 10.7% | 73.6% | 14.8% | 0.9% |  |  |
| photo: foreign animals on trail cameras | 420 | 12.1% | 48.1% | 16.4% | 23.3% |  |  |
| photo: empty trail-camera frames | 130 | 0.0% | 5.4% | 6.2% | 88.5% |  |  |
| both, clean: fused | 1200 | 90.4% | 5.0% | 4.6% | 0.0% | 97.5% | 99.8% |
| both, clean: sound alone | 1200 | 53.3% | 18.2% | 28.5% | 0.0% | 76.4% | 99.7% |
| both, clean: photo alone | 1200 | 89.7% | 2.7% | 7.5% | 0.1% | 96.1% | 99.9% |
| both, rain and night photo: fused | 1200 | 79.8% | 9.8% | 10.4% | 0.0% | 89.0% | 97.6% |
| both, rain and night photo: sound alone | 1200 | 49.2% | 24.3% | 24.0% | 2.5% | 71.3% | 100.0% |
| both, rain and night photo: photo alone | 1200 | 58.3% | 13.8% | 26.4% | 1.5% | 76.5% | 95.6% |
| both: strangers | 600 | 8.0% | 84.2% | 7.8% | 0.0% |  |  |
| sound and photo of different species | 600 | 17.2% | 21.5% | 61.3% | 0.0% |  |  |

Confidence error when half of all animals are strangers: 0.039 (0 is perfect).

## Sound recognition, by window and recording

Chosen on the calibration split: head + Perch blend, denoise 0.3.

| Variant | window | window_noisy | noisy_minus5dB | recording | recording_balanced | overlap_both_found |
| --- | --- | --- | --- | --- | --- | --- |
| perch zero-shot (baseline) | 79.4% | 76.8% | 72.2% | 83.7% | 62.8% | 52.9% |
| head, denoise 0.0 | 85.2% | 81.9% | 80.8% | 88.7% | 75.9% | 60.8% |
| head + Perch blend, denoise 0.0 | 85.8% | 82.4% | 80.8% | 88.9% | 77.2% | 61.9% |
| head, denoise 0.3 | 85.0% | 82.2% | 79.5% | 88.9% | 78.7% | 60.8% |
| head + Perch blend, denoise 0.3 | 85.5% | 82.4% | 79.5% | 88.7% | 77.1% | 61.8% |
| head, denoise 0.6 | 84.8% | 81.4% | 77.5% | 88.4% | 78.8% | 60.5% |
| head + Perch blend, denoise 0.6 | 85.7% | 82.2% | 78.1% | 88.7% | 77.1% | 61.0% |
| head, denoise 1.0 | 84.8% | 81.4% | 77.5% | 88.1% | 78.6% | 60.2% |
| head + Perch blend, denoise 1.0 | 85.5% | 82.5% | 78.1% | 88.4% | 75.5% | 60.8% |

## Photo recognition, animal already found

Chosen on the calibration split: head + denoiser.

| Variant | clean | night | blur | blocked | clean_balanced |
| --- | --- | --- | --- | --- | --- |
| BioCLIP 2 as published, names only | 95.2% | 58.5% | 79.7% | 79.4% |  |
| names only, after night school | 95.4% | 74.5% | 86.6% | 85.3% | 93.8% |
| head, clean photos only | 96.0% | 75.0% | 87.2% | 85.6% | 95.8% |
| head, degraded photos too | 96.3% | 77.4% | 88.6% | 87.5% | 96.3% |
| head + denoiser | 96.3% | 77.5% | 88.6% | 87.3% | 96.2% |
| head + species names | 96.3% | 77.4% | 88.2% | 87.5% | 96.3% |

## Telling strangers from known species (area under the curve)

| Signal | Sound | Photo |
| --- | --- | --- |
| low top probability | 0.844 | 0.8892 |
| small margin | 0.8088 | 0.8855 |
| entropy | 0.8515 | 0.8942 |
| nearest neighbour | 0.8967 | 0.9358 |
| 8 neighbours | 0.8947 | 0.9264 |
| leftover | 0.7102 |  |
| rival species name |  | 0.9775 |
| **All combined** | 0.8992 | 0.9774 |
| Combined, if the name list lacked the hidden species |  | 0.9348 |

## Grouping what it does not know

```json
{
 "sound": {
  "observations": 213,
  "groups": 7,
  "grouped": 0.826,
  "purity": 0.845,
  "adjusted_rand": 0.463,
  "nmi": 0.586,
  "groups_marked_artefact": 1,
  "artefact_groups_that_really_are": 1
 },
 "photo": {
  "observations": 1257,
  "groups": 13,
  "grouped": 0.827,
  "purity": 0.94,
  "adjusted_rand": 0.759,
  "nmi": 0.811,
  "groups_marked_artefact": 2,
  "artefact_groups_that_really_are": 1
 }
}
```

## Leftover listening

```json
{
 "1 - top probability": {
  "stranger_alone_vs_known": 0.8764,
  "hidden_stranger_vs_known_in_noise": 0.5558,
  "hidden_stranger_vs_two_knowns": 0.6465
 },
 "distance, whole clip": {
  "stranger_alone_vs_known": 0.8866,
  "hidden_stranger_vs_known_in_noise": 0.5632,
  "hidden_stranger_vs_two_knowns": 0.6496
 },
 "distance, animal part only": {
  "stranger_alone_vs_known": 0.8639,
  "hidden_stranger_vs_known_in_noise": 0.6935,
  "hidden_stranger_vs_two_knowns": 0.6388
 },
 "leftover: distance": {
  "stranger_alone_vs_known": 0.4009,
  "hidden_stranger_vs_known_in_noise": 0.5051,
  "hidden_stranger_vs_two_knowns": 0.4389
 },
 "leftover: share of clip": {
  "stranger_alone_vs_known": 0.7381,
  "hidden_stranger_vs_known_in_noise": 0.8052,
  "hidden_stranger_vs_two_knowns": 0.6887
 },
 "leftover: distance x share": {
  "stranger_alone_vs_known": 0.5729,
  "hidden_stranger_vs_known_in_noise": 0.706,
  "hidden_stranger_vs_two_knowns": 0.5705
 },
 "similarity of the leftover to the hidden animal alone": 0.6835,
 "similarity of the whole clip to the hidden animal alone": 0.5432
}
```

## Taught from a few examples

Tested on other photographers and recordists than the examples came from.

| Examples | Recognised afterwards | Known species given the new name | Other untaught species given the new name |
| --- | --- | --- | --- |
| sound, 1 example | 79.6% | 3.9% | 16.1% |
| sound, 3 examples | 85.6% | 1.8% | 5.4% |
| sound, 5 examples | 87.7% | 1.1% | 3.3% |
| image, 1 example | 94.1% | 1.0% | 6.7% |
| image, 3 examples | 96.6% | 0.7% | 5.1% |
| image, 5 examples | 96.6% | 0.5% | 4.1% |

## Answering from a list it was never trained on

Text and the sound model's own classes only, with no trained heads. All 48 species are on the list; every species counts equally.

| Input | Species with trained heads | Species never taught |
| --- | --- | --- |
| photo, clean, 48 labels | 94.7% | 74.4% |
| photo, night, 48 labels | 70.3% | 47.8% |
| sound, 48 labels | 62.0% | 37.1% |

When the photo's species is not on the list: 79.2% are flagged, and so are 2.7% of species that are on it.

## The Ghost Population: each part removed in turn, under faults we injected

| condition | model | auc | logloss | brier | trend_error | finds_fault_auc |
| --- | --- | --- | --- | --- | --- | --- |
| clean | full | 0.9786 | 0.1861 | 0.0563 | 0.0378 | nan |
| clean | no roll call | 0.9788 | 0.1862 | 0.0567 | 0.0403 | nan |
| clean | no unlabelled | 0.9772 | 0.1918 | 0.0583 | 0.0317 | nan |
| clean | no scores | 0.9774 | 0.1916 | 0.0579 | 0.0331 | nan |
| muted | full | 0.9682 | 0.2351 | 0.0721 | 0.0729 | 0.8923 |
| muted | no roll call | 0.9605 | 0.2842 | 0.0851 | 0.1167 | nan |
| muted | no unlabelled | 0.9670 | 0.2371 | 0.0728 | 0.0637 | 0.8992 |
| muted | no scores | 0.9644 | 0.2468 | 0.0761 | 0.0647 | 0.8908 |
| partly muted | full | 0.9712 | 0.2215 | 0.0673 | 0.0613 | 0.7143 |
| partly muted | no roll call | 0.9691 | 0.2365 | 0.0715 | 0.0782 | nan |
| high notes lost | full | 0.9650 | 0.2437 | 0.0735 | 0.0673 | 0.8093 |
| high notes lost | no roll call | 0.9586 | 0.2806 | 0.0823 | 0.1006 | nan |
| slow decay | full | 0.9720 | 0.2184 | 0.0664 | 0.0626 | 0.7205 |
| slow decay | no roll call | 0.9696 | 0.2336 | 0.0700 | 0.0808 | nan |
| false alarms | full | 0.9601 | 0.2787 | 0.0829 | 0.0692 | 0.8262 |
| false alarms | no roll call | 0.9533 | 0.3208 | 0.0907 | 0.1018 | nan |
| firmware unlogged | full | 0.9737 | 0.2079 | 0.0635 | 0.0571 | nan |
| firmware unlogged | no roll call | 0.9728 | 0.2123 | 0.0648 | 0.0588 | nan |
| firmware unknown | full | 0.9787 | 0.1860 | 0.0563 | 0.0374 | nan |
| firmware unknown | no roll call | 0.9788 | 0.1861 | 0.0567 | 0.0398 | nan |

## The Ghost Population: verdicts and trends

```json
{
 "auc": 0.9783,
 "logloss": 0.1881,
 "f1": 0.9196,
 "accuracy": 0.9206,
 "calibration_error": 0.0123,
 "loss_auc": 0.9509,
 "verdict_acc_all": 0.8383,
 "verdict_acc_when_sure": 0.8992,
 "undecidable": 0.1483,
 "loss_precision": 0.8619,
 "loss_recall": 0.6485,
 "raw_loss_precision": 0.3884,
 "raw_loss_recall": 0.4653,
 "trend_error_all": 0.0442,
 "raw_trend_error_all": 0.1167,
 "interval_cover_all": 0.9,
 "interval_cover_region": 0.9667,
 "trend_bias": -0.0175,
 "fixed_by_plan": 78.625,
 "fixed_by_raw_decline": 65.7417,
 "fixed_by_most_sites": 73.3917,
 "fixed_by_random": 61.55,
 "fixed_by_perfect_foresight": 106.35,
 "bias_by_wave": {
  "W0": 0.008,
  "W1": -0.009,
  "W2": -0.004,
  "W3": -0.009
 }
}
```
