"""Write docs/LITERATURE.md and docs/references.bib. References come from outputs/references.json (checked against OpenAlex and DataCite); numbers come from our own output files."""
import json, re; from pathlib import Path
R = Path(__file__).parents[1]; O = R / "outputs"; J = lambda f: json.loads((O / f).read_text()); REF = J("references.json"); used = []
def c(k):
    if k not in used: used.append(k)
    r = REF[k]; a = r["authors"]; n = a[0].split(",")[0].split()[-1] if "," not in a[0] else a[0].split(",")[0]; n = "van " + n if "van Merri" in a[0] else n; m = a[1].split()[-1] if len(a) > 1 else ""; return f"[{n}{' and ' + m if len(a) == 2 else ' et al.' if len(a) > 2 else ''}, {r['year']}](#{k})"
si, so, b, e = J("eval_image_strangers.json"), J("eval_sound_strangers.json"), None, J("eval_end_to_end.json"); I, A = si["single signals, stranger vs known AUC"], so["single signals, stranger vs known AUC"]; l = J("eval_leftover.json"); im = J("eval_image.json")["recognition"]; t = J("eval_teach.json"); g = J("validate_ghost.json"); mp = J("nilgiris.json")
import pandas as pd; bench = pd.read_csv(O / "bench_ghost.csv").set_index(["condition", "model"])["logloss"]; f = lambda x: f"{x:.3f}"
night = " This was still being tested when this page was written, and the numbers elsewhere in this repository do not use it."
if (O / "eval_night.json").exists(): n = J("eval_night.json"); night = f" On our held-out photos, naming species straight from text on simulated night frames went from {n['night']['before']:.0%} to {n['night']['after']:.0%}, and on clean photos from {n['clean']['before']:.1%} to {n['clean']['after']:.1%}."
v_ = J("validate_visits.json"); w_ = v_["weighted mistakes corrected by 30 units"]["visits really find 85% and misreport 2%"]; vv = dict(sites=v_["tested on whole sites it had no labels for"]["sites"], new=w_["expected learning (now)"], old=w_["doubt alone (before)"], raw=w_["largest raw declines"])
T = f"""# Literature survey

What earlier work solved, where it stops, what we took from it and what we added. Every reference was checked against OpenAlex, DataCite or Crossref on 24 December 2026, and the numbers are from our own held-out tests, so each comparison is an experiment and not an opinion.

## The gap in one paragraph

Wildlife recognition and occupancy statistics grew up apart. Recognition papers report accuracy on clips and photos and stop there. Occupancy papers mostly begin after detection, with the detector's output as their input. In between sits the question this mission asks: when a species falls silent, is it the forest or the sensor? Answering it needs a recogniser that knows its own hit rate, a detector that admits what it has never seen, and a trend model that can suspect the equipment. Roll Call joins the three.

## 1. Recognising wildlife from sound

{c('birdnet')} showed that one network can monitor thousands of bird species, and {c('stowell')} set out what remained open: few labels, overlapping calls, unfamiliar species, and changes of recording device. {c('ghani')} then found that embeddings from bird-trained models transfer to frogs, bats and marine mammals better than general audio embeddings do, which is why a small head on a frozen encoder is enough. {c('perch2')} is an open encoder that reports leading results on the BirdSet and BEANS benchmarks, and {c('whale')} found that it transfers even to underwater sound. {c('birdset')} documents the shift from clean focal recordings to real soundscapes.

**What we took.** Perch 2, frozen, with light heads trained on recorders kept apart from the test.
**What we added.** Section 4, for the sounds that no head explains.

## 2. Recognising wildlife from camera traps

{c('terra')} is the warning every camera-trap system must answer: accuracy collapses at camera locations not seen in training. {c('mega')} made the two-step pipeline standard, first find the animal, then name it, and {c('pw')} maintains that detector today. {c('bioclip')} and {c('bioclip2')} replaced closed species lists with an image and text space covering the tree of life. {c('tuia')} reviews the field and calls for models that work with ecologists and not only for them.

**What we took.** MegaDetector v6 and BioCLIP 2.
**What we added.** Two repairs. The detector was built for large ground animals and misses frogs and small birds, so we demoted it from gatekeeper to one clue among several: separating known animals from empty frames rose from AUC {si['animal present vs empty AUC, clean']['detector_alone_on_known']:.2f} to {si['animal present vs empty AUC, clean']['known']:.2f}. And BioCLIP 2 weakens in the dark, which section 3 treats.

## 3. Learning without labels

{c('dino')} showed that a network can teach itself by matching its own output across altered views of one image. {c('wise')} showed that fine-tuning a large model on one task costs it robustness elsewhere, and {c('psd')} used self-distillation to make image and text models sturdier.

**What we added.** Night school. The encoder learns, with no labels, to describe a dark, blurred or blocked photo as its frozen former self describes the clean one. Because the target is its own old space, the text names still work.{night}

## 4. Hearing several animals at once

{c('mixit')} learned to separate sounds from mixtures alone, and {c('denton')} showed that this improves bird classification in noise. Separation needs a second trained network and does not say whether a separated voice is *known*.

**What we added.** Leftover listening. Perch 2's clip embedding is exactly the average of 64 time and pitch patches, so an explanation can be subtracted from it without a separation network. A hidden stranger under a known call is told from a known call in noise with AUC {l['leftover: share of clip']['hidden_stranger_vs_known_in_noise']:.2f}, against {l['distance, whole clip']['hidden_stranger_vs_known_in_noise']:.2f} for whole-clip distance. It is a weak detector on its own and we use it only to raise priority.

## 5. Admitting ignorance

{c('scheirer')} defined open-set recognition, and {c('openmax')} brought it to deep networks. {c('msp')} set the baseline of distrusting low confidence. {c('vaze')} argued that a good closed-set classifier already does most of the work. {c('knn')} used the distance to the nearest known example. {c('mcm')} brought in the text side of vision-language models, and {c('neglabel')} compared an image with a large set of names that are *not* on the list.

We ran the main ideas on our ten hidden species (area under the curve; 0.5 is chance):

| Idea | Earlier work | Sound | Photo |
| --- | --- | --- | --- |
| Low confidence | {c('msp')} | {f(A['low top probability'])} | {f(I['low top probability'])} |
| Nearest known example | {c('knn')} | {f(A['nearest neighbour'])} | {f(I['nearest neighbour'])} |
| Names not on the list | {c('neglabel')}, {c('mcm')} | not used | {f(I['rival species name'])} |
| Leftover | ours | {f(A['leftover'])} | does not apply |
| **All combined** | ours | **{f(so['combined, stranger vs known AUC'])}** | **{f(si['combined, stranger vs known AUC'])}** |

**What we added.** The rival names are the species that could really turn up in India, not random words. The scorer that combines the signals learns from *pseudo-strangers*, known species hidden in turn, so it never sees a real stranger before the test. Without the hidden species in the name list, the photo score is {f(si['stranger vs known AUC if the name list lacked the hidden species'])}. For photos the rival names do most of the work, and the credit for that idea belongs to the papers above.

## 6. From strangers to new species

{c('hdbscan')} finds groups of uneven density without being told how many there are. {c('gcd')} framed the sorting of unlabelled images that may be known or new. {c('proto')} and {c('tip')} showed that a class can be learned from a handful of examples.

**What we added.** Each group must first survive the dull explanations: background, empty frames, or one recorder that made nearly all of it. Then the loop closes. Name a stranger once on the dashboard and the system recognises {t['image, 1 example']['recognised_afterwards']:.0%} of its later photos and {t['sound, 1 example']['recognised_afterwards']:.0%} of its later recordings, giving that name wrongly to {t['image, 1 example']['known_species_wrongly_given_the_name']:.1%} of photos and {t['sound, 1 example']['known_species_wrongly_given_the_name']:.1%} of recordings of known species.

## 7. Presence, absence and imperfect detection

{c('occ1')} stated the principle this mission turns on: not detecting a species does not mean it is absent. {c('occ2')} extended it to colonisation and local extinction over time. {c('royle')} and {c('miller')} added false positives. For machine detections, {c('chambert')} used how often a detector fired, and {c('rhinehart')} used its raw scores in place of a yes or no. {c('dorazio')} modelled many species together.

**What we took.** The dynamic model, false positives, and raw scores.
**What we added.** A hidden health state for every sensor in every survey, judged for each species only from the *others* at that place. Under injected faults, the error score (log loss, lower is better):

| Fault | Full model | Without roll call | Without raw scores |
| --- | --- | --- | --- |
{chr(10).join("| " + k[0].upper() + k[1:] + " | " + " | ".join(f"{bench[(k, m)]:.3f}" if (k, m) in bench.index else "not tested" for m in ("full", "no roll call", "no scores")) + " |" for k in dict.fromkeys(i[0] for i in bench.index))}

## 8. Separating real change from changing effort

{c('hill')} is the closest ancestor of roll call: it measures recording effort by the share of common "benchmark" species that were reported. {c('phillips')} corrected maps in the same spirit, using records of similar species as the background. {c('isaac')} compared methods for citizen-science trends and warned that simple ones mislead. {c('hurlbert')} and {c('gotelli')} gave the correction for uneven sampling that we use on the map.

**What we added.** Hill's correction works on map cells over whole time periods. We bring it down to a single sensor in a single survey, let it carry doubt and not only a correction factor, and separate a deaf sensor from one that raises false alarms. We then replay history with effort and firmware held still and divide the difference between causes by Shapley values, after {c('shap')}.

**The same bias in the real Nilgiris.** In {sum(x['records'] for x in mp['cells']):,} public records, the number of species reported per map cell follows the number of records closely (rank correlation {mp['link_seen_effort']}). With effort made equal, the link vanishes ({mp['link_expected_effort']}).

## 9. Where to look next

{c('howard')} gave the rule: information is worth the mistakes it is expected to prevent, and nothing if it could not change a decision. {c('canessa')} brought it to applied ecology.

**What we took.** The expected value of sample information, which allows for a visit that misses an animal.
**What we added.** It is worked out over our 16 possible histories of each species at each site, so a visit today counts for what it says about a loss in the past, and the plan is made again after every reviewed result. In simulated visits to {vv['sites']} confirmed sites with hidden labels, 30 units corrected {vv['new']:.0f} weighted mistakes. Planning by doubt alone corrected {vv['old']:.0f}, and visiting the largest raw declines {vv['raw']:.0f}.

## 10. The Nilgiris and the Western Ghats

{c('ramesh')} recorded restored and natural forest in the Western Ghats and found that birds told the sites apart where total sound did not, which argues for naming species over summing noise. {c('arasumani')} measured how plantations replaced two-thirds of the montane grassland in the nearby Palani Hills, the kind of change that makes real local losses likely. {c('ross')} asks for recorders to answer basic ecological questions and not only to raise alerts.

## 11. Honest confidence

{c('guo')} showed that modern networks are overconfident and that a single temperature repairs much of it. {c('bh')} controls the share of false discoveries when many tests are made at once. We fit one sharpness value per sense on calibration recordists, and test habitat links with false-discovery control.

## What is new here, and what is not

| Claim | Status |
| --- | --- |
| Perch 2, BioCLIP 2, MegaDetector, HDBSCAN, occupancy models | Earlier work, used as published |
| Rival names, nearest neighbour, few-shot examples | Earlier ideas, adapted and measured |
| Sensor health from the other species, per survey, with doubt | An extension of {c('hill')} that we did not find elsewhere |
| Subtracting explained patches from an exactly additive embedding | We did not find this elsewhere |
| Recogniser hit rates setting how much silence is worth | A direct join of sections 1 and 7 that we did not find in one system |

"Did not find" means exactly that. This survey was done during the hackathon, in hours, and it is not exhaustive.

## References

"""
def fmt(k): r = REF[k]; a = r["authors"]; return f"- <a id=\"{k}\"></a>{', '.join(a[:3])}{' et al.' if len(a) > 3 else ''} ({r['year']}). {r['title'].rstrip('.')}. {('*' + r['venue'] + '*. ') if r['venue'] else ''}<{r['doi']}>"
(R / "docs").mkdir(exist_ok=True); (R / "docs/LITERATURE.md").write_text(T + "\n".join(fmt(k) for k in sorted(used, key=lambda k: (REF[k]["authors"][0].split(",")[0].split()[-1], REF[k]["year"]))) + "\n")
(R / "docs/references.bib").write_text("\n\n".join("@article{" + k + ",\n  title = {" + REF[k]["title"] + "},\n  author = {" + " and ".join(REF[k]["authors"]) + "},\n  year = {" + str(REF[k]["year"]) + "},\n  journal = {" + (REF[k]["venue"] or "") + "},\n  url = {" + REF[k]["doi"] + "}\n}" for k in used) + "\n"); print(len(used), "references", "unused:", set(REF) - set(used)); 
def cite(k): return dict(name=re.match(r"\[(.*?)\]", c(k))[1], title=REF[k]["title"], url=REF[k]["doi"])
ROWS = [("Is a silent species gone, or is the sensor deaf?", "Occupancy models allow for missed and false detections. Hill's method judges recording effort by how many common species were reported.", f"Each sensor in each survey is judged by the other species it still reports. With sensors muted on purpose, the error falls from {bench[('muted', 'no roll call')]:.3f} to {bench[('muted', 'full')]:.3f} (log loss).", ["occ1", "occ2", "miller", "rhinehart", "hill"]),
 ("Has it ever met this animal?", "Distance to known examples, and comparison with names that are not on the list.", f"We compare with species that could really occur in India, and tune on known species hidden in turn. Strangers are told from known species with AUC {si['combined, stranger vs known AUC']:.2f} for photos and {so['combined, stranger vs known AUC']:.2f} for sound.", ["scheirer", "vaze", "knn", "neglabel"]),
 ("What is under the loud call?", "Separation networks split a recording into sources before naming them.", f"We subtract the explained part from the encoder's own additive grid, with no second network. Hidden strangers are found with AUC {l['leftover: share of clip']['hidden_stranger_vs_known_in_noise']:.2f}, against {l['distance, whole clip']['hidden_stranger_vs_known_in_noise']:.2f} for the whole clip.", ["mixit", "denton", "perch2"]),
 ("How does a stranger get a name?", "Clustering without a set number of groups, and learning a class from a few examples.", f"Name one example on the dashboard and it recognises {t['image, 1 example']['recognised_afterwards']:.0%} of later photos and {t['sound, 1 example']['recognised_afterwards']:.0%} of later recordings of that species.", ["hdbscan", "gcd", "proto", "tip"]),
 ("Did the forest change, or did the effort?", "Simple trends from uneven records mislead. Rarefaction compares places at equal effort.", "We replay the surveys with effort and firmware held still, and share out the difference between the causes.", ["isaac", "phillips", "gotelli", "shap"]),
 ("Can it cope with a place it has never seen?", "Camera-trap accuracy collapses at new locations. Broad biological encoders transfer better.", "Every score here is measured on photographers and recordists kept out of training, with frogs and small birds that the usual detector misses.", ["terra", "bioclip2", "ghani", "mega"])]
(O / "literature.json").write_text(json.dumps(dict(count=len(used), rows=[dict(question=a, before=b_, ours=o, refs=[cite(k) for k in r]) for a, b_, o, r in ROWS]), indent=1, ensure_ascii=False))
