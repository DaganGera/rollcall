# Full results

Written by `tools/build_results.py` from the files in `outputs/`. Test recordists, photographers and sites never appear in training.

## What the finished predictor does with each kind of input

| Input | n | Names a species | Says unfamiliar | Says unsure | Says no animal | Best guess right | Right when it names one |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sound: known species | 344 | 69.5% | 8.4% | 22.1% | 0.0% | 88.1% | 99.6% |
| sound: known species in rain, wind, engines | 344 | 66.6% | 8.4% | 23.8% | 1.2% | 86.6% | 100.0% |
| sound: strangers | 223 | 2.7% | 59.6% | 37.7% | 0.0% |  |  |
| sound: no animal | 176 | 0.0% | 4.0% | 2.8% | 93.2% |  |  |
| photo: known species, clean | 964 | 90.9% | 1.9% | 7.0% | 0.3% | 95.4% | 99.3% |
| photo: known species, night | 964 | 47.7% | 12.2% | 37.0% | 3.0% | 67.5% | 97.0% |
| photo: known species, blur | 964 | 62.1% | 8.7% | 28.0% | 1.1% | 83.8% | 98.0% |
| photo: known species, blocked | 964 | 66.9% | 8.1% | 22.9% | 2.1% | 84.5% | 99.2% |
| photo: strangers | 1281 | 8.6% | 77.2% | 12.9% | 1.3% |  |  |
| photo: foreign animals on trail cameras | 420 | 10.2% | 32.9% | 36.9% | 20.0% |  |  |
| photo: empty trail-camera frames | 130 | 0.0% | 4.6% | 7.7% | 87.7% |  |  |
| both, clean: fused | 1200 | 90.7% | 5.6% | 3.7% | 0.0% | 98.2% | 99.6% |
| both, clean: sound alone | 1200 | 53.3% | 17.1% | 29.6% | 0.0% | 76.4% | 99.7% |
| both, clean: photo alone | 1200 | 88.3% | 3.2% | 8.4% | 0.1% | 96.3% | 99.3% |
| both, rain and night photo: fused | 1200 | 75.7% | 12.6% | 11.7% | 0.0% | 89.0% | 98.0% |
| both, rain and night photo: sound alone | 1200 | 49.2% | 20.8% | 27.5% | 2.5% | 71.3% | 100.0% |
| both, rain and night photo: photo alone | 1200 | 45.9% | 15.0% | 36.2% | 2.9% | 66.7% | 96.9% |
| both: strangers | 600 | 7.7% | 86.8% | 5.5% | 0.0% |  |  |
| sound and photo of different species | 600 | 20.8% | 26.5% | 52.7% | 0.0% |  |  |

Confidence error when half of all animals are strangers: 0.059 (0 is perfect).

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

Chosen on the calibration split: head, degraded photos too.

| Variant | clean | night | blur | blocked | clean_balanced |
| --- | --- | --- | --- | --- | --- |
| bioclip zero-shot (baseline) | 95.2% | 58.5% | 79.7% | 79.4% | 93.8% |
| head, clean photos only | 95.6% | 60.9% | 79.7% | 80.2% | 95.8% |
| head, degraded photos too | 95.5% | 68.5% | 84.4% | 85.6% | 95.6% |
| head + denoiser | 95.6% | 67.8% | 83.4% | 86.1% | 95.7% |
| head + species names | 95.6% | 68.3% | 84.2% | 85.5% | 95.7% |

## Telling strangers from known species (area under the curve)

| Signal | Sound | Photo |
| --- | --- | --- |
| low top probability | 0.844 | 0.8808 |
| small margin | 0.8088 | 0.8781 |
| entropy | 0.8515 | 0.8834 |
| nearest neighbour | 0.8967 | 0.9384 |
| 8 neighbours | 0.8947 | 0.9353 |
| leftover | 0.7102 |  |
| rival species name |  | 0.981 |
| **All combined** | 0.8992 | 0.9808 |
| Combined, if the name list lacked the hidden species |  | 0.9341 |

## Grouping what it does not know

```json
{
 "sound": {
  "observations": 205,
  "groups": 9,
  "grouped": 0.693,
  "purity": 0.942,
  "adjusted_rand": 0.37,
  "nmi": 0.577,
  "groups_marked_artefact": 3,
  "artefact_groups_that_really_are": 3
 },
 "photo": {
  "observations": 1248,
  "groups": 20,
  "grouped": 0.921,
  "purity": 0.933,
  "adjusted_rand": 0.891,
  "nmi": 0.849,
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
