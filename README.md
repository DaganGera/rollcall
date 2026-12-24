# Roll Call

A teacher calling names knows two kinds of silence: the pupil is absent, or the pupil is there and did not answer. Forest sensors do not know the difference. Roll Call does.

It listens to recordings and looks at camera-trap photos from the Nilgiris, names the species it knows, says so when it meets one it does not, and works out which "disappearances" are real and which are only a failing microphone.

**[Open the live demo](https://marcbenjames007--rollcall.us-east.modal.run)**. It sleeps when nobody is using it, so the first page can take a few seconds.

![The page opens above the real Nilgiri plateau at dawn. Four animals are calling, and the page explains that the sensor still works](docs/opening.jpg)

The page is one flight over the real Nilgiri hills, from dawn to night. Four real recordings are calling. Silence one and the others vouch for the sensor. Silence all four and the sensor is the suspect.

![A photo with a chital and two langurs. The chital is named and the langurs, which it was never taught, are marked as unfamiliar](docs/table.jpg)

Give it a photo with several animals and each one gets its own name, or an honest "unfamiliar". Give it a bottle and it says so.

![Ten species at 120 sites, showing where each one most likely still lives](docs/register.png)

**Play it:** the dashboard has a guessing game built from real confirmed sites. An animal has gone silent. Has it left, or was it only missed? Roll Call is right on 64 of the 75 cases, and it never saw the answer for the site it is judging. Believing every silence is right on 47.

![The guessing game: ten species, four surveys and one silence to judge](docs/game.png)

## What we found in the organisers' data

- **SP05 and SP07 are disappearing and the sensors hid it.** SP07's raw detections rose by about 3 points while its real range fell by about 15.
- **SP02 and SP08 only look as if they are declining, and SP09 only looks as if it is growing.** Shorter recordings and new firmware explain most of it.
- **Raw records suggest five links between species and habitat. Confirmed sites support one.**
- **North is the most urgent region, closely followed by Central.** North holds the most unresolved doubt, Central the most expected losses. SP07, SP01 and SP03 are being lost most in all three.
- The field plan spends all 30 units on 18 blind sites, with at least two in every region.

## How often it is right

Every row is measured on sites, recordists and photographers kept out of training. The full tables are in [docs/RESULTS.md](docs/RESULTS.md).

<!-- results -->

| Question | This system | Simple alternative |
| --- | --- | --- |
| When it says a species was lost, it was | 86% | 39% (raw records) |
| Average error in a species trend, in points | 4.4 | 11.7 (raw records) |
| 90% trend intervals that contain the truth | 90% | none given |
| Species present or absent, correct | 92% | none measured |
| Error score with silently muted sensors (log loss, lower is better) | 0.235 | 0.284 (same model, no roll call) |
| Species right from sound and photo together | 98% | 96% (photo alone), 76% (sound alone) |
| The same in heavy noise and night vision | 89% | 76% (photo alone), 71% (sound alone) |
| Species right from a recording | 88% | 84% (Perch 2 as published) |
| Species right from a night photo, animal already found | 77% | 59% (BioCLIP 2 as published) |
| When it names a species from a recording, it is right | 99.6% | names every clip |
| Photos of species it was never taught, given a wrong name | 11% | 100% (a plain classifier) |
| Later photos of a new species recognised after one example | 94% | 0% (a plain classifier) |
| The same for recordings | 80% | 0% (a plain classifier) |
| Photos of species it was never taught, picked from a list of 48 names | 74% | 2% (chance) |
| Unfamiliar photos sorted into pure groups | 94% | none given |
| Background noise given a species name | 0% | 100% (a plain classifier) |

<!-- end -->

## Literature survey

[docs/LITERATURE.md](docs/LITERATURE.md) reviews 46 papers across bioacoustics, camera traps, open-set recognition and occupancy statistics. It says what each solved, where it stops, what we took from it and what we added, and it tests the main earlier ideas on our own held-out data. BibTeX is in [docs/references.bib](docs/references.bib). In short:

| Question | Closest earlier work | What we added |
| --- | --- | --- |
| Is a silent species gone, or is the sensor deaf? | Occupancy models (MacKenzie et al., 2002; Miller et al., 2011); recorder effort from common species (Hill, 2011) | A hidden health state for each sensor in each survey, judged from the other species |
| Has it met this animal before? | Nearest neighbours (Sun et al., 2022); names not on the list (Jiang et al., 2024) | Rival names limited to species that could occur in India; tuning on known species hidden in turn |
| What is under the loud call? | Sound separation (Wisdom et al., 2020; Denton et al., 2022) | Subtracting the explained patches, with no second network |
| Did the forest change, or the effort? | Citizen-science trends (Isaac et al., 2014); rarefaction (Hurlbert, 1971) | Replaying history with effort and firmware held still |

## Run it

Python 3.12 and ffmpeg. The models download once; after that nothing touches the network.

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python tools/get_models.py
python -m rollcall.server                 # dashboard at http://127.0.0.1:8791, API docs at /docs
```

The public demo is the same app on [Modal](https://modal.com): `modal deploy deploy/modal_app.py`. There, each visitor's taught names are kept apart from everyone else's and are forgotten when the site sleeps.

Score a folder of test files. Files that share a name (`dawn_12.wav`, `dawn_12.jpg`) are treated as one observation:

```bash
python -m rollcall.predict --folder test_data --meta context.csv --out predictions.csv
python -m rollcall.predict call.wav photo.jpg --elevation 1900 --hour 6
```

`context.csv` is optional: `name, elevation, hour, habitat`. Whenever an animal is found the output holds a `best_guess`, even if the status is `unfamiliar` or `ambiguous`, so it can be scored as a plain classifier too. The API takes the same inputs at `POST /api/predict` and `POST /api/batch`.

Answer in your own words. Give any list of names, common or scientific, and it picks from the list, offline. It works even for species it was never trained on, because the photo encoder reads the name and the sound encoder knows 14,597 species. `noise` and `unknown` are understood too. With `--train`, it learns from a folder of labelled examples first:

```bash
python -m rollcall.anylist --labels "great hornbill, Bos gaurus, spotted deer, noise" --folder test_data --out answers.csv
python -m rollcall.anylist --train train_data --folder test_data --out answers.csv      # one subfolder per label
```

Rebuild the Ghost Population outputs from the raw tables:

```bash
python -m rollcall.ghost_report data/ghost outputs/ghost
```

## The six ideas

**1. Roll call.** If one species goes quiet at a site, perhaps it left. If every species goes quiet on the same microphone in the same survey, the microphone is ill. The model gives each sensor a hidden health state, judged for each species only from the *other* species there, so a species can never vouch for itself. All 16 possible histories of presence are weighed, not just the likeliest. *With microphones muted at random, removing this one idea raises the error score from about 0.24 to 0.29.*
Code: `rollcall/ghost_model.py`. Check: `python tools/bench_ghost.py`.

**2. Replaying history.** To learn why a count changed, we replay every survey as if the recording time, weather and firmware had never changed, and share the difference fairly between the causes (Shapley values).
Code: `rollcall/ghost_report.py`. Check: `python tools/validate_ghost.py`.

**3. Leftover listening.** Perch 2 describes a clip as the exact average of 64 small patches of time and pitch. That makes it possible to subtract: remove the patches the recognised species explains, remove the background, and see whether an animal is left. *A hidden stranger under a known call is told from a known call in noise with AUC 0.81, against 0.56 for the usual distance score.* At a 5% false-alarm rate it still catches only about one in five, so it raises priority and does not decide alone.
Code: `rollcall/leftover.py`. Check: `python tools/train_leftover.py`.

**4. What silence is worth.** This is where the two missions meet. The recogniser's own hit rate for each species sets how many silent visits are needed before absence is believable: about 10 for a grey hornbill, about 26 for a wild boar, if each calls on 30% of visits.
Code: `rollcall/silence.py`. Use: `python -m rollcall.silence predictions.csv visits.csv`.

**5. Night school.** Camera traps work in the dark, and the photo encoder did not. We gave it 4,333 unlabelled photos of Indian wildlife along with the training photos, damaged them, and taught it to describe each damaged photo as it would describe the clean one. No labels are involved. *Reading species names straight from text, accuracy on night photos rose from 59% to 74%, with no loss on clean ones; with the trained heads it is 77%.* The damage used in training differs from the damage in the test. The price is that slightly more untaught species get a wrong name (11%, up from 9%).
Code: `kaggle/image2`. Check: `outputs/eval_night.json`.

**6. It learns a stranger from one example.** Name an unfamiliar animal on the dashboard and it is recognised from then on, without retraining. *From one example it recognises 94% of later photos and 80% of later recordings of that species, by other photographers and recordists. It wrongly gives the new name to 1.0% of photos and 3.9% of recordings of known species.* Other untaught species are the weak spot: 7% of their photos and 16% of their recordings get the new name after one example, falling to 5% of each after three.
Code: `rollcall/teach.py`. Check: `python tools/train_teach.py`.

## Field notes, improved with Adaption

**Try it on the dashboard, under Adaption:** pick a real case, compare our draft with Adaption's version, then edit the note and try to sneak a mistake past the check.

![A real case on the dashboard: the evidence on the left, Adaption's wording on the right, and the check that stopped a planted mistake](docs/adaption.png)

Every answer comes with a short note a ranger can act on. The wording was improved with [Adaption](https://adaptionlabs.ai), and it runs offline.

1. **Our data.** The system wrote 1,600 pairs of evidence and a plain draft note from calibration recordings and photos, and 300 more from the test ones.
2. **Adaptive Data** rewrote the 1,600 notes under a brief we wrote: plain words, copied numbers, doubt kept as doubt.
3. **Our evidence check** (`rollcall/notes.py`) rejects a note if it holds a number, species or reason that is not in the evidence, states doubt as fact, hides a disagreement, or urges a visit nobody asked for. 1,598 passed. Two were thrown out because they hid that the sound and the photo disagreed.
   To test the check itself, `tools/plant_mistakes.py` plants simple mistakes in good notes: a wrong number, a wrong animal, false certainty, an invented reason, a needless visit. It caught 2,417 of 2,440 (99%).
4. **Phrase book.** Names and numbers are taken out of the approved notes, so their wording can be filled with new evidence, with no network and no language model. Each filled note is checked again. If none fits, the plain note is shown.

| Judged by | Drafts | After Adaption |
| --- | --- | --- |
| Adaption's own quality score, out of 10 | 5.0 (grade D) | 8.4 (grade B) |
| Our rubric for staying true to the evidence, scored by Adaption's judge on 100 notes, out of 10 | 7.3 | 8.3 |

On the 300 held-out cases, 64% get wording from Adaption and the rest get the plain note. Both scores come from an automatic judge, not from rangers. Our check reads words and numbers, not meaning, so it can miss a subtle mistake. Only species names, percentages and our own sentences were sent to Adaption: no media, no places and none of the organisers' data.

We also tried Adaption's AutoScientist: one round of training for a small language model (Qwen3.5-2B) on an earlier set of 1,575 approved notes. Adaption's own evaluation gives it a win rate of 70%. We have not tested it ourselves, so it is not part of the system.

Dataset `4935159a-9b0e-4bc8-a1a5-8b06d12108f6`; all figures are in [outputs/adaption.json](outputs/adaption.json).
Code: `tools/adaption_run.py`, `tools/build_phrases.py`. Check: `pytest tests/test_notes.py`.

## The same trap in the real Nilgiris

Public records show the mission's problem at full size. Across 516,160 bird, mammal and amphibian records from GBIF, the cells with the most species are mostly the cells with the most records (rank correlation 0.79). Compare 200 records from each cell and the link disappears (0.01). The dashboard shows both maps, and marks 31 cells with too few records to judge.
Check: `python tools/build_map.py`.

## How it knows what it does not know

Ten species, among them the great hornbill, Nilgiri tahr and dhole, were never taught to it. Six signals can give a stranger away: low confidence, a narrow margin, entropy, distance to the nearest example, distance to the eight nearest, and either the leftover (sound) or a better-fitting name from 1,278 other species (photo). The scorer that combines them learned from *pseudo-strangers*, groups of known species hidden from it in turn. The real ten were only used for testing.

**It still offers a name.** The photo is compared with 1,278 species that could occur in India, and the sound with 14,597. On photos of the ten species it never met, the first name is right 72% of the time and one of the first five 88%. It only says the name aloud when the match is strong; then it is right 86% of the time by photo and 81% by sound. The answer still counts as unfamiliar. Two of the ten are beyond it: the Nilgiri sholakili (0%) and the star-eyed bush frog (19%), which it takes for close relatives. Check: `python tools/eval_leads.py`.

Unfamiliar observations are then grouped by likeness. Each group is checked for the dull explanations first: background noise, empty frames, or one recorder that made nearly all of it.

## When things go wrong

| Input | What happens |
| --- | --- |
| Silent, clipped, very short, 8 to 96 kHz, one dead channel | Read, repaired where possible, and the problem is stated |
| Rain, wind, engines, white noise, mains hum | "No animal here", never a species |
| Night, blurred, blocked, sideways or cut-off photo | Read, with lower confidence |
| Covered lens, corrupt or empty file | "Nothing usable"; the other sense still answers |
| Two species calling at once, or several in one photo | Each one named separately, with a count |
| A bottle, a toy, a chair, a person | "Not an animal: this looks like a bottle" |
| A rare animal it was never taught | "Probably a Nilgiri tahr, which I was never taught", but only when the match is strong |
| Sound and photo disagree | Reported as perhaps two animals, with confidence cut |
| Impossible elevation, hour or habitat | Ignored, and said so |
| A species far outside its range | Flagged for a visit, but the evidence is not overruled |

Tests: `pytest -n 3`.

## What to know before trusting it

- Perch 2 and BioCLIP 2 were trained by others on public archives such as Xeno-canto and iNaturalist. Our test files, and the "strangers", may have been among them. Our own training never saw them, but the encoders might have.
- The list of 1,278 names includes the ten hidden species, as any real species list would. Without them the photo stranger score falls from AUC 0.98 to 0.93. The lion-tailed macaque is still called a Nilgiri langur in about four photos of ten.
- The 88% for recordings follows the species mix of the test set. If every species counts equally it is 77%, because the rarer ones have few recordings to learn from. Running the real files through the finished program gives 80% for sound and 96% for photos on that more even mix (`python tools/check_live.py 0 1`).
- For sound, a stranger is called unfamiliar about 65% of the time. Most of the rest are "unsure"; 3% get a wrong name.
- Gaur and the fungoid frog have no usable recordings, and several mammals and frogs have only a few. They depend on photos.
- Night, blur, blockage and noise in the tests are simulated. Elevation ranges and activity hours were compiled by hand and only nudge the answer.
- Ghost Population settings were tuned on the same confirmed sites used to test them (five folds), and we designed the injected faults, so expect slightly worse on new data. The brief does not say whether 30 units is a total or per region; we read it as a total.
- The size rule for groups was chosen on known species. An earlier version had been adjusted after seeing the hidden ones; we removed it.
- From a supplied list, sound is much weaker than photos for species it was never taught: 37% right among 48 names, against 74%.
- Tiger, leopard and elephant have only 8, 3 and 4 recordings. The public archive that holds them no longer serves the files.
- Only 17 held-out photos were truly infrared or grey. Both encoders got 16 right, so the night gain is shown on simulated night photos only.
- Ideas that failed and were removed or left at low weight: doubling the sound training data (slightly worse on the same calibration recordings), impostor species (none of 90 pairs held up), a habitat-change term, a rival-name signal for sound, and the self-supervised denoiser, which we kept at a low setting because calibration chose it but which gave no clear gain on test data.

## Rebuild from nothing

`kaggle/sound` and `kaggle/image` collect the media and compute the embeddings on a free Kaggle GPU. `kaggle/image2` runs night school on top, and its `image_*` files replace the first ones. `kaggle/names` builds the text encoder and the table of names. Put the embeddings in `data/raw`, then:

```bash
python tools/train_brain.py sound && python tools/train_leftover.py && python tools/build_brain.py sound
python tools/train_brain.py image && python tools/build_brain.py image
python tools/evaluate.py && python tools/build_strangers.py && python tools/build_links.py
python tools/train_teach.py && python tools/eval_anylist.py && python tools/build_map.py
python tools/build_proof.py && python tools/build_results.py && python tools/build_literature.py
```

## Data and licences

| Source | Used for | Licence |
| --- | --- | --- |
| Adaption Adaptive Data | Rewording 1,600 of our own field notes | Our own generated text |
| Ooty Hacks Ghost Population tables | Second mission | Organisers' |
| GBIF media, mostly Xeno-canto and iNaturalist: 1,836 recordings, 6,769 photos | Training and testing | Creative Commons, per file; mostly non-commercial |
| GBIF occurrence counts for the Nilgiris | Map of species and effort | Counts only, from [GBIF](https://www.gbif.org) |
| ESC-50 | Rain, wind, engines | CC BY-NC 3.0 |
| Caltech Camera Traps (LILA): 1,120 frames | Empty frames and foreign animals | CDLA-Permissive |
| Perch 2, ONNX conversion | Sound encoder, frozen | Apache-2.0 |
| BioCLIP 2, 8-bit | Photo encoder, top layers retrained without labels (night school), and text encoder | MIT |
| eBird taxonomy and iNaturalist | Common names of species | Names only |
| MegaDetector v6 (YOLOv9-c) | Finding animals in photos | See its Zenodo record 15398270; YOLOv9 code is GPL/AGPL family |
| D-FINE-S, trained on Objects365 | Naming everyday things, finding every animal in a group | Apache-2.0 |
| COCO 2017 validation photos | Fitting and testing the "is it an animal?" check | Annotations CC BY 4.0; photos under their Flickr licences |
| [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) | Real heights of the Nilgiris on the opening page | Public data; sources listed on its page |
| three.js, Lenis | Drawing the hills, smooth scrolling | MIT |
| Imbue, Instrument Sans | Typefaces | SIL Open Font Licence |

The collected media is not redistributed here. The few demo files are credited in [web/samples/CREDITS.md](web/samples/CREDITS.md). Because most of the training media is non-commercial, treat the trained heads as non-commercial too.
