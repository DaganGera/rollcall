# Model card

What each part is, what it learned from, and when not to use it. Scores are in [RESULTS.md](RESULTS.md); how each line of the brief is met is in [BRIEF.md](BRIEF.md).

| Part | What it is | Learned from | Trained by us? |
| --- | --- | --- | --- |
| Sound encoder | Perch 2, frozen | Public bird and wildlife recordings | No |
| Second listener (names calls off the list) | BirdNET+ V3.0, frozen; seven weights and a limit fitted by us | Public wildlife recordings up to spring 2026 | No |
| Photo encoder | BioCLIP 2, 8-bit, top layers retrained | *Night school*: 4,333 unlabelled photos of Indian wildlife, plus our training photos | Yes, without labels |
| Animal finder | MegaDetector v6 | Public camera-trap collections | No |
| Everyday-object finder | D-FINE-S | Objects365 | No |
| Species heads | Two small linear heads, one for sound and one for photos | 38 Nilgiri species, from GBIF media (gaur and the fungoid frog from photos only) | Yes |
| Stranger score | A logistic score over six signals | Known species, hidden in turn | Yes |
| "Is it an animal at all?" | A logistic score over what the other parts see | Held-back wildlife, empty frames, everyday objects, people, insects, spiders, reptiles, plants, fungi | Yes |
| Presence model | A dynamic occupancy model with a hidden health state for each sensor, solved exactly | The organisers' tables; labels from the 60 CAL sites only | Yes |
| Visit planner | Expected value of an imperfect visit, with an exact optimiser | Nothing: two assumed rates, 85% and 2% | Not learned |

**How the data was kept apart.** Recordings are split by recordist, photos by photographer, and the presence model by whole site and, separately, by whole region. The ten "never taught" species were used only for testing. Files that appear twice are removed first.

**Settings** such as cut-offs were chosen on calibration data, not on the test files. The one exception is the presence model, whose settings were tuned on the same 60 sites that test it, in five folds.

**Do not use it to**

- count animals. It estimates whether a species is present, not how many there are;
- treat SP01 to SP10 as real species, or their trends as real Nilgiri trends. The organisers' tables are a simulation;
- decide alone on enforcement, or on people's safety near dangerous animals;
- declare a species gone from one empty visit. It will tell you how many are needed;
- publish exact locations of rare animals.

**Known weak spots.** Calls of rarely recorded mammals (tiger, leopard, elephant), some small frogs, very small animals in a wide photo, and real infrared photos, of which only 17 were available to test. The two visit rates are assumptions until rangers measure them.

**Check the files.** `python tools/get_models.py` downloads the encoders and compares each with a fixed SHA-256 checksum.
