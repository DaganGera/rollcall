# The brief, line by line

Every sentence of the two mission documents, what Roll Call does about it, how well that works on data it never learned from, and where to look. Numbers come from files in `outputs/`; weak spots are stated where they belong.

What each model learned from is in the [model card](MODEL_CARD.md). Check the whole page at once: `pytest tests/test_brief.py` turns the rules below into tests, two of them with the network cut.

## Mission 02, section 4: core technical requirements

### A. Data preprocessing and integration

| The brief asks | What happens | Evidence and code |
| --- | --- | --- |
| Process heterogeneous audio, image and tabular datasets | 14 sound and 9 image formats, a context table for a folder, and the six Ghost Population tables | `rollcall/sound.py`, `rollcall/image.py`, `rollcall/ghost_data.py` |
| Handle missing values, duplicates and inconsistent annotations | Ghost tables: 1,153 duplicate rows dropped, 260 percentages stored as text converted, 443 sensor failures separated from real zeros, and each repair counted. Media: a file saved twice is flagged as a copy of the first. Old and new scientific names are merged | `outputs/ghost/summary.json`, `rollcall/patterns.py`, `tests/test_patterns.py` |
| Extract meaningful biological features | Perch 2 describes sounds, BioCLIP 2 describes photos, and our own heads sit on top | `rollcall/heads.py` |
| Integrate ecological information across independent sources | Elevation, hour and habitat adjust each answer. GBIF records of 516,160 sightings show the same sampling trap in the real hills | `rollcall/species.py`, `tools/build_map.py` |

### B. Acoustic and visual species recognition

| The brief asks | What happens | Evidence and code |
| --- | --- | --- |
| Identify known species through vocalisations and imagery | 38 Nilgiri species | By sound and photo together 98%, by photo 96%, by sound 88%. When it commits to a name it is right 99% of the time |
| Detect overlapping signals and multiple animals | Every animal in a photo is outlined and named separately. Overlapping voices are listed, and *leftover listening* removes the known call to see whether another animal is underneath | `rollcall/leftover.py`, `tests/test_things.py` |
| Separate environmental noise from meaningful signals | Rain, wind and engines are never given a species name (176 held-out clips). A bottle, a chair or a leaf is called what it is | No clip of rain, wind or engine was given a species name. 97% of photos of everyday objects, 98% of people and 91% of empty trail-camera frames get "no animal" |
| Handle low-quality, blurred and obstructed observations | The photo encoder was retrained, without labels, to describe a damaged photo as it describes the clean one | On simulated night photos, from outline to answer: 79% right. Blurred 88%, partly blocked 86% |

### C. Multimodal intelligence

| The brief asks | What happens | Evidence and code |
| --- | --- | --- |
| Combine acoustic, visual and ecological evidence | Calibrated opinions are multiplied over a common prior | Sound and photo together 98%, photo alone 96%, sound alone 76%. In rain and at night: 89%, 76%, 71%. `outputs/eval_end_to_end.json` |
| Resolve conflicting predictions | Conflict is measured. Past a limit the answer becomes "perhaps two animals" and confidence is cut | Pairs of different species are given one confident name 17% of the time |
| Stay reliable when a modality is missing | A missing or broken sense is left out, never counted as "nothing there" | `tests/test_api.py`, `tests/test_image.py` |
| Assess ecological plausibility | A species far outside its range or hours is flagged for a visit, but the evidence is not overruled | `ecology()` in `rollcall/species.py` |

### D. Self-supervised learning and pattern discovery

| The brief asks | What happens | Evidence and code |
| --- | --- | --- |
| Representations from unlabelled observations | *Night school*: 4,333 unlabelled photos of Indian wildlife, no labels used | Names read from night photos: 59% before, 74% after. `kaggle/image2`, `outputs/eval_night.json` |
| Discover recurring patterns, cluster related unfamiliar observations | Our 1,470 unfamiliar and noise files form 20 groups. In **any folder you give it**, unfamiliar files that seem to be the same animal share a pattern number | Purity 94% for photos, 85% for sounds. New folders of species it never met: 91% of photos and 96% of recordings are grouped with their own kind |
| Distinguish biological similarity from artefacts | Each group is first checked for the dull explanations: noise, empty frames, or one recorder that made nearly all of it. A group of copies is not a repeated sighting | `rollcall/clusters.py`, `rollcall/patterns.py` |

### E. Open-set recognition and novelty detection

| The brief asks | What happens | Evidence and code |
| --- | --- | --- |
| Tell apart known species, unfamiliar observations, noise, and ambiguous ones | Exactly these four verdicts, plus "unreadable" for broken files | `test_the_four_verdicts` in `tests/test_brief.py` |
| Avoid forcing unfamiliar observations into known categories | Six signals of strangeness, learned by hiding known species in turn. The ten test species were never used to tune it | Of 1,281 photos of ten species it never met, 9% get a wrong name; of 223 recordings, 3%. |

### F. Ecological intelligence and explainability

| The brief asks | What happens | Evidence and code |
| --- | --- | --- |
| Analyse distribution and unusual patterns | The Ghost Population register, trends by region, and the map of real records | `outputs/ghost/`, dashboard |
| Evaluate predictions using habitat and environment | See C, ecological plausibility | `rollcall/species.py` |
| Confidence scores and evidence-based explanations | Each answer has a probability, the reasons, and **what would change it**, found by removing each piece of evidence and asking again. Field notes worded with Adaption are checked against the evidence | Confidence error 3.9 points when half of all animals are strangers. `rollcall/notes.py` |
| Prioritise unusual observations | A visit priority from 0 to 100, from strangeness, conflict, unusual place and leftover sound | `priority` in every answer |

## The submission portal's own page for this mission

The portal words the mission more briefly, with four criteria of its own.

| The portal asks | The answer | Where |
| --- | --- | --- |
| Multimodal evidence fusion, and resilience when modalities are missing | Sound, photo and place are combined, and each works alone. In noise and darkness both senses together beat the better single one | C above; `fuse()` in `rollcall/predict.py`, `tests/test_api.py` |
| Open-set novelty recognition and unsupervised pattern discovery | Of 1,281 photos of ten species it never met, 9% get a wrong name; of 223 recordings, 3%. Unfamiliar files in any folder are grouped without labels | D and E above; `rollcall/patterns.py` |
| Ecological plausibility checks and explainable evidence outputs | Range, height, hour and habitat are checked. Each answer gives its reasons and what would overturn it | C and F above; `rollcall/species.py` |
| Interactive dashboard clarity and live prototype execution | [The live demo](https://marcbenjames007--rollcall.us-east.modal.run) runs the full models on your own files | Section 5 below |
| Distinguish known species, unfamiliar observations and noise; never force a category | Four verdicts, with "unsure" as an answer in its own right | E above |
| Resolve conflicting predictions, and surface unusual observations for review | Conflict is measured and reported; every answer has a visit priority | C and F above |
| Prepare for the mid-hackathon second phase | The Ghost Population is part of the same program, and the recogniser's hit rates feed it | The secret mission, below |

## Section 5: interactive visualisation

| The brief asks for | Where it is on the dashboard |
| --- | --- |
| Species recognition results, spectrograms, camera-trap observations, prediction confidence | **Show it anything**: your own files or the samples |
| Unknown biological clusters | **From the notebook**, *Sorting the strangers* |
| Biodiversity trends | **It looked safe. It was vanishing.** Ten species, four surveys |
| Ecological correlations | **From the notebook**, *False friends*: raw records suggest five links between species and habitat, and confirmed sites support one |
| Investigation priorities | **16 visits that settle the most doubt**. Record a practice visit there and the plan changes |

## Section 6: evaluation criteria

| Criterion | The number that answers it |
| --- | --- |
| Accuracy of known species recognition | By sound and photo together 98%, by photo 96%, by sound 88%. When it commits to a name it is right 99% of the time |
| Effectiveness of unknown species detection | Of 1,281 photos of ten species it never met, 9% get a wrong name; of 223 recordings, 3%. |
| Multimodal data integration | In noise and darkness, both senses together get 89% right. The better single sense gets 76% |
| Noise resilience and uncertainty handling | No clip of rain, wind or engine was given a species name. 97% of photos of everyday objects, 98% of people and 91% of empty trail-camera frames get "no animal" |
| Quality of pattern clustering | 94% purity for photos, 85% for sounds |
| Explainability and scientific reasoning | Each answer says what would overturn it. [48 papers reviewed](LITERATURE.md), with the main earlier ideas tested on our own data |
| Overall functionality and innovation | Runs offline on a laptop, and learns a new species from one example (94% of later photos) |

## The secret mission: the Ghost Population

| The brief asks | What happens | Evidence |
| --- | --- | --- |
| Address data inconsistencies | See A. A sensor that recorded for zero minutes is a failure, not an absence | `outputs/ghost/summary.json` |
| Probability of presence across all survey periods | 4,800 probabilities: 120 sites, 10 species, 4 surveys | Right on 92% of held-out confirmed sites (95% range 91 to 93), and 92% when whole regions are held out. `occupancy_probabilities.csv` |
| Genuine losses and misleading trends | Every site and species gets a verdict: genuine loss, hidden loss, false loss, or undecidable | When it says "lost", it is right 86% of the time, and still 86% when a whole region's labels are hidden. Raw records: 39%. `site_species_verdicts.csv`, `trend_verdicts.csv` |
| Quantify uncertainty | A range with every probability and trend | The 90% ranges hold the truth 90% of the time |
| High-priority regions | North 94, then Central 90, South 69 | `region_priority.csv` |
| Optimise field verification | An exactly optimised plan: 16 blind sites, 30 of 30 units, at least two in every region. Each site is worth what an imperfect visit is expected to teach, and the plan is worked out again after each reviewed result | In simulated visits to confirmed sites with hidden labels it corrects 53 weighted mistakes, against 35 for the largest raw declines and 37 at random. `field_plan.csv`, `rollcall/field.py`, `outputs/validate_visits.json` |
| CAL for development, BLIND kept independent | Labels exist only for the 60 CAL sites. Tests hold out whole CAL sites | `test_blind_sites_stay_blind` |
| Integrate into the existing platform, core works offline | One dashboard, one program. The hit rate of the recogniser sets how many silent visits are needed before absence is believable | `rollcall/silence.py`, two tests with the network cut |
| "Discover what is truly disappearing, not merely what is no longer being detected" | **SP05 and SP07.** SP07's raw records rose by about 3 points while its real range fell by about 15 | `trend_verdicts.csv` |

## What the brief does not ask for

It never mentions plants. They are the habitat here, not the subject, so Roll Call does not claim to be a plant guide. Someone may still photograph a leaf, so it says "a plant" and stops short of calling it an animal: 94% of 247 plant photos are not called an animal, and two in three are called a plant.
