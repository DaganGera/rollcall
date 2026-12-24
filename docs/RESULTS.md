# Full results

Written by `tools/build_results.py` from the files in `outputs/`. Test recordists, photographers and sites never appear in training.

## What the finished predictor does with each kind of input

| Input | n | Names a species | Says unfamiliar | Says unsure | Says no animal | Best guess right | Right when it names one |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sound: known species | 344 | 67.7% | 9.6% | 22.7% | 0.0% | 88.1% | 99.6% |
| sound: known species in rain, wind, engines | 344 | 63.7% | 10.5% | 24.7% | 1.2% | 86.6% | 100.0% |
| sound: strangers | 223 | 1.8% | 64.6% | 33.6% | 0.0% |  |  |
| sound: no animal | 176 | 0.0% | 4.0% | 2.8% | 93.2% |  |  |
| photo: known species, clean | 964 | 88.2% | 0.9% | 9.5% | 1.3% | 96.1% | 99.3% |
| photo: known species, night | 964 | 62.2% | 8.3% | 23.7% | 5.8% | 78.5% | 96.2% |
| photo: known species, blur | 964 | 76.3% | 8.4% | 14.9% | 0.3% | 88.4% | 98.1% |
| photo: known species, blocked | 964 | 72.7% | 10.6% | 15.1% | 1.6% | 86.3% | 98.7% |
| photo: strangers | 1281 | 8.7% | 70.0% | 20.3% | 1.0% |  |  |
| photo: foreign animals on trail cameras | 420 | 17.6% | 38.3% | 13.6% | 30.5% |  |  |
| photo: empty trail-camera frames | 130 | 4.6% | 1.5% | 3.1% | 90.8% |  |  |
| both, clean: fused | 1200 | 90.3% | 5.1% | 4.6% | 0.0% | 97.5% | 99.8% |
| both, clean: sound alone | 1200 | 49.2% | 18.2% | 32.7% | 0.0% | 76.4% | 99.7% |
| both, clean: photo alone | 1200 | 86.7% | 1.8% | 10.8% | 0.7% | 97.1% | 99.4% |
| both, rain and night photo: fused | 1200 | 78.7% | 10.6% | 10.5% | 0.2% | 88.7% | 98.5% |
| both, rain and night photo: sound alone | 1200 | 47.7% | 24.3% | 25.4% | 2.5% | 71.3% | 100.0% |
| both, rain and night photo: photo alone | 1200 | 60.6% | 8.7% | 26.7% | 4.1% | 76.7% | 93.9% |
| both: strangers | 600 | 7.5% | 81.8% | 10.7% | 0.0% |  |  |
| sound and photo of different species | 600 | 17.5% | 25.5% | 57.0% | 0.0% |  |  |

Confidence error when half of all animals are strangers: 0.038 (0 is perfect).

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
| clean | full | 0.9807 | 0.1774 | 0.0534 | 0.0329 | nan |
| clean | no second listener | 0.9786 | 0.1861 | 0.0563 | 0.0378 | nan |
| clean | no roll call | 0.9807 | 0.1774 | 0.0539 | 0.0360 | nan |
| clean | no unlabelled | 0.9799 | 0.1807 | 0.0545 | 0.0298 | nan |
| clean | no scores | 0.9801 | 0.1803 | 0.0541 | 0.0298 | nan |
| muted | full | 0.9687 | 0.2313 | 0.0709 | 0.0640 | 0.8923 |
| muted | no second listener | 0.9682 | 0.2351 | 0.0721 | 0.0729 | 0.8923 |
| muted | no roll call | 0.9634 | 0.2723 | 0.0815 | 0.1081 | nan |
| muted | no unlabelled | 0.9679 | 0.2327 | 0.0713 | 0.0574 | 0.8992 |
| muted | no scores | 0.9668 | 0.2369 | 0.0726 | 0.0593 | 0.8908 |
| partly muted | full | 0.9737 | 0.2121 | 0.0648 | 0.0558 | 0.7143 |
| partly muted | no second listener | 0.9712 | 0.2215 | 0.0673 | 0.0613 | 0.7143 |
| partly muted | no roll call | 0.9719 | 0.2250 | 0.0683 | 0.0718 | nan |
| high notes lost | full | 0.9666 | 0.2368 | 0.0714 | 0.0603 | 0.8093 |
| high notes lost | no second listener | 0.9650 | 0.2437 | 0.0735 | 0.0673 | 0.8093 |
| high notes lost | no roll call | 0.9611 | 0.2690 | 0.0787 | 0.0920 | nan |
| slow decay | full | 0.9743 | 0.2100 | 0.0642 | 0.0555 | 0.7205 |
| slow decay | no second listener | 0.9720 | 0.2184 | 0.0664 | 0.0626 | 0.7205 |
| slow decay | no roll call | 0.9725 | 0.2228 | 0.0673 | 0.0742 | nan |
| false alarms | full | 0.9639 | 0.2582 | 0.0773 | 0.0668 | 0.8262 |
| false alarms | no second listener | 0.9601 | 0.2787 | 0.0829 | 0.0692 | 0.8262 |
| false alarms | no roll call | 0.9567 | 0.3077 | 0.0878 | 0.1044 | nan |
| firmware unlogged | full | 0.9762 | 0.1964 | 0.0598 | 0.0516 | nan |
| firmware unlogged | no second listener | 0.9737 | 0.2079 | 0.0635 | 0.0571 | nan |
| firmware unlogged | no roll call | 0.9753 | 0.2004 | 0.0610 | 0.0529 | nan |
| firmware unknown | full | 0.9807 | 0.1775 | 0.0534 | 0.0324 | nan |
| firmware unknown | no second listener | 0.9787 | 0.1860 | 0.0563 | 0.0374 | nan |
| firmware unknown | no roll call | 0.9807 | 0.1776 | 0.0539 | 0.0354 | nan |

## The Ghost Population: verdicts and trends

```json
{
 "auc": 0.9799,
 "logloss": 0.181,
 "f1": 0.9217,
 "accuracy": 0.9229,
 "calibration_error": 0.0119,
 "loss_auc": 0.9542,
 "verdict_acc_all": 0.8442,
 "verdict_acc_when_sure": 0.9069,
 "undecidable": 0.1675,
 "loss_precision": 0.8873,
 "loss_recall": 0.6238,
 "raw_loss_precision": 0.3884,
 "raw_loss_recall": 0.4653,
 "trend_error_all": 0.0367,
 "raw_trend_error_all": 0.1167,
 "interval_cover_all": 0.9,
 "interval_cover_region": 1.0,
 "trend_bias": -0.0117,
 "fixed_by_plan": 70.7,
 "fixed_by_raw_decline": 57.35,
 "fixed_by_most_sites": 72.9,
 "fixed_by_random": 59.9167,
 "fixed_by_perfect_foresight": 102.0667,
 "bias_by_wave": {
  "W0": 0.002,
  "W1": -0.014,
  "W2": -0.003,
  "W3": -0.011
 }
}
```

## Photos of anything at all

Whole photos through the finished program, by `tools/evaluate_whole.py`. Half of the everyday, insect, spider, reptile, plant and fungus photos taught the animal check; these are the other half, by other photographers or of other objects.

| Photo of | n | Names a Nilgiri species | Unfamiliar animal | Unsure | No animal | Says plant or fungus | Kind right when unfamiliar |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coco: animal, clean | 244 | 19.3% | 54.9% | 21.3% | 4.5% |  |  |
| coco: object, clean | 275 | 0.4% | 2.2% | 0.7% | 96.7% |  |  |
| coco: person, clean | 60 | 0.0% | 1.7% | 0.0% | 98.3% |  |  |
| empty: empty, clean | 130 | 4.6% | 1.5% | 3.1% | 90.8% |  |  |
| empty: empty, night | 130 | 1.5% | 2.3% | 3.1% | 93.1% |  |  |
| extra: fungus, clean | 62 | 0.0% | 4.8% | 1.6% | 93.5% | 11.3% |  |
| extra: insect, clean | 180 | 1.1% | 83.9% | 12.8% | 2.2% |  | 99.3% |
| extra: plant, clean | 247 | 0.8% | 3.6% | 2.0% | 93.5% | 65.6% |  |
| extra: reptile, clean | 147 | 4.8% | 92.5% | 2.7% | 0.0% |  | 97.1% |
| extra: spider, clean | 81 | 0.0% | 90.1% | 8.6% | 1.2% |  | 91.8% |
| foreign: wild, clean | 420 | 17.6% | 38.3% | 13.6% | 30.5% |  |  |
| known: wild, clean | 964 | 88.2% | 1.0% | 9.3% | 1.5% |  |  |
| known: wild, night | 964 | 62.2% | 8.4% | 23.7% | 5.7% |  |  |
| stranger: wild, clean | 1281 | 8.6% | 69.6% | 20.8% | 1.1% |  |  |

## Answering from a supplied list, as the finished program does it

The same 48 names, through `rollcall/anylist.py` itself.

|  | Files | Right | Right if every species counts equally |
| --- | --- | --- | --- |
| photo, clean, never taught | 412 | 83.7% | 74.9% |
| photo, clean, taught | 331 | 96.7% | 96.2% |
| photo, night, never taught | 435 | 60.5% | 54.4% |
| photo, night, taught | 322 | 76.1% | 73.1% |
| sound, clean, never taught | 223 | 80.7% | 39.1% |
| sound, clean, taught | 344 | 86.9% | 70.5% |

## Grouping unfamiliar files in a new folder

Ten species it was never taught. The likeness needed was chosen on other species.

|  | Files grouped with their own kind | Files put in some group | Agreement with the true species (adjusted Rand index) |
| --- | --- | --- | --- |
| photo | 90.5% | 94.2% | 0.828 |
| sound | 95.9% | 90.6% | 0.864 |

## Choosing field visits

Simulated visits to 45 of the 60 confirmed sites at a time, 150 rounds, labels hidden from the model. The planner always assumes that a visit finds 85% of the animals there and wrongly reports 2% of the others. The figures are mistakes corrected by 30 units, weighted by conservation importance.

| What visits are really like | expected learning (now) | doubt alone (before) | largest raw declines | random |
| --- | --- | --- | --- | --- |
| visits really find 60% and misreport 2% | 24.3 | 14.2 | 8.1 | 17.5 |
| visits really find 85% and misreport 2% | 52.5 | 44.8 | 33.0 | 37.5 |
| visits really find 95% and misreport 2% | 64.4 | 56.8 | 43.7 | 46.3 |
| visits really find 85% and misreport 10% | 38.1 | 31.4 | 20.5 | 24.4 |

## The Ghost Population on sites and regions it had no labels for

|  | Labels | Presence right | 95% range | Brier score | Log loss | Losses called | Of those, real | 95% range | Real losses found |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tested on whole sites it had no labels for | 2400 | 92.3% | 91.1% to 93.4% | 0.0552 | 0.1847 | 71 | 88.7% | 80.6% to 95.0% | 62.4% |
| tested on whole regions it had no labels for | 2400 | 92.5% | 91.5% to 93.8% | 0.0551 | 0.1848 | 68 | 91.2% | 84.1% to 97.0% | 61.4% |
| raw records |  |  |  |  |  | 121 | 38.8% |  | 46.5% |

The model reads the unlabelled detections of every site, including the held-out ones. Only the labels are hidden.


## New sightings from the field

Newest iNaturalist sightings from the southern Western Ghats, whatever the species. Most species are not on the taught list. The sound code changed after set 1 had been seen, and its limit for saying a name after set 2; both changes were chosen on other recordings. The row before that change is the only blind one for set 2.

|  | Files | Right | Too broad | Wrong | Silent | Right when it names | Birds right | Mammals right | Frogs right |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Photos | 229 | 71.6% | 5.2% | 4.4% | 18.8% | 88.2% | 77.3% | 77.2% | 45.0% |
| Recordings, set 1 | 97 | 60.8% | 0.0% | 9.3% | 29.9% | 86.8% | 82.3% | 30.0% | 0.0% |
| Recordings, set 2 (added after 12 January 2026) | 77 | 79.2% | 1.3% | 3.9% | 15.6% | 93.8% | 80.3% |  | 0.0% |
| Recordings, set 2, before the limit for saying a name was lowered | 77 | 74.0% | 1.3% | 3.9% | 20.8% | 93.4% | 75.0% |  | 0.0% |

Of 60 plant photos mixed in, 0 were called an animal. Frog calls are its weakest point.
