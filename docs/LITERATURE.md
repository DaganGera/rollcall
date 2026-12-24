# Literature survey

What earlier work solved, where it stops, what we took from it and what we added. Every reference was checked against OpenAlex, DataCite or Crossref on 24 December 2026, and the numbers are from our own held-out tests, so each comparison is an experiment and not an opinion.

## The gap in one paragraph

Wildlife recognition and occupancy statistics grew up apart. Recognition papers report accuracy on clips and photos and stop there. Occupancy papers mostly begin after detection, with the detector's output as their input. In between sits the question this mission asks: when a species falls silent, is it the forest or the sensor? Answering it needs a recogniser that knows its own hit rate, a detector that admits what it has never seen, and a trend model that can suspect the equipment. Roll Call joins the three.

## 1. Recognising wildlife from sound

[Kahl et al., 2021](#birdnet) showed that one network can monitor thousands of bird species, and [Stowell, 2022](#stowell) set out what remained open: few labels, overlapping calls, unfamiliar species, and changes of recording device. [Ghani et al., 2023](#ghani) then found that embeddings from bird-trained models transfer to frogs, bats and marine mammals better than general audio embeddings do, which is why a small head on a frozen encoder is enough. [van Merriënboer et al., 2025](#perch2) is an open encoder that reports leading results on the BirdSet and BEANS benchmarks, and [Burns et al., 2025](#whale) found that it transfers even to underwater sound. [Rauch et al., 2024](#birdset) documents the shift from clean focal recordings to real soundscapes.

**What we took.** Perch 2, frozen, with light heads trained on recorders kept apart from the test.
**What we added.** Section 4, for the sounds that no head explains.

## 2. Recognising wildlife from camera traps

[Beery et al., 2018](#terra) is the warning every camera-trap system must answer: accuracy collapses at camera locations not seen in training. [Beery et al., 2019](#mega) made the two-step pipeline standard, first find the animal, then name it, and [Hernandez et al., 2024](#pw) maintains that detector today. [Stevens et al., 2024](#bioclip) and [Gu et al., 2025](#bioclip2) replaced closed species lists with an image and text space covering the tree of life. [Tuia et al., 2022](#tuia) reviews the field and calls for models that work with ecologists and not only for them.

**What we took.** MegaDetector v6 and BioCLIP 2.
**What we added.** Two repairs. The detector was built for large ground animals and misses frogs and small birds, so we demoted it from gatekeeper to one clue among several: separating known animals from empty frames rose from AUC 0.86 to 1.00. And BioCLIP 2 weakens in the dark, which section 3 treats.

## 3. Learning without labels

[Caron et al., 2021](#dino) showed that a network can teach itself by matching its own output across altered views of one image. [Wortsman et al., 2022](#wise) showed that fine-tuning a large model on one task costs it robustness elsewhere, and [Andonian et al., 2022](#psd) used self-distillation to make image and text models sturdier.

**What we added.** Night school. The encoder learns, with no labels, to describe a dark, blurred or blocked photo as its frozen former self describes the clean one. Because the target is its own old space, the text names still work. On our held-out photos, naming species straight from text on simulated night frames went from 59% to 74%, and on clean photos from 95.2% to 95.4%.

## 4. Hearing several animals at once

[Wisdom et al., 2020](#mixit) learned to separate sounds from mixtures alone, and [Denton et al., 2022](#denton) showed that this improves bird classification in noise. Separation needs a second trained network and does not say whether a separated voice is *known*.

**What we added.** Leftover listening. Perch 2's clip embedding is exactly the average of 64 time and pitch patches, so an explanation can be subtracted from it without a separation network. A hidden stranger under a known call is told from a known call in noise with AUC 0.81, against 0.56 for whole-clip distance. It is a weak detector on its own and we use it only to raise priority.

## 5. Admitting ignorance

[Scheirer et al., 2012](#scheirer) defined open-set recognition, and [Bendale and Boult, 2016](#openmax) brought it to deep networks. [Hendrycks and Gimpel, 2016](#msp) set the baseline of distrusting low confidence. [Vaze et al., 2022](#vaze) argued that a good closed-set classifier already does most of the work. [Sun et al., 2022](#knn) used the distance to the nearest known example. [Ming et al., 2022](#mcm) brought in the text side of vision-language models, and [Jiang et al., 2024](#neglabel) compared an image with a large set of names that are *not* on the list.

We ran the main ideas on our ten hidden species (area under the curve; 0.5 is chance):

| Idea | Earlier work | Sound | Photo |
| --- | --- | --- | --- |
| Low confidence | [Hendrycks and Gimpel, 2016](#msp) | 0.844 | 0.889 |
| Nearest known example | [Sun et al., 2022](#knn) | 0.897 | 0.936 |
| Names not on the list | [Jiang et al., 2024](#neglabel), [Ming et al., 2022](#mcm) | not used | 0.978 |
| Leftover | ours | 0.710 | does not apply |
| **All combined** | ours | **0.899** | **0.977** |

**What we added.** The rival names are the species that could really turn up in India, not random words. The scorer that combines the signals learns from *pseudo-strangers*, known species hidden in turn, so it never sees a real stranger before the test. Without the hidden species in the name list, the photo score is 0.935. For photos the rival names do most of the work, and the credit for that idea belongs to the papers above.

## 6. From strangers to new species

[Campello et al., 2013](#hdbscan) finds groups of uneven density without being told how many there are. [Vaze et al., 2022](#gcd) framed the sorting of unlabelled images that may be known or new. [Snell et al., 2017](#proto) and [Zhang et al., 2022](#tip) showed that a class can be learned from a handful of examples.

**What we added.** Each group must first survive the dull explanations: background, empty frames, or one recorder that made nearly all of it. Then the loop closes. Name a stranger once on the dashboard and the system recognises 94% of its later photos and 80% of its later recordings, giving that name wrongly to 1.0% of photos and 3.9% of recordings of known species.

## 7. Presence, absence and imperfect detection

[MacKenzie et al., 2002](#occ1) stated the principle this mission turns on: not detecting a species does not mean it is absent. [MacKenzie et al., 2003](#occ2) extended it to colonisation and local extinction over time. [Royle and Link, 2006](#royle) and [Miller et al., 2011](#miller) added false positives. For machine detections, [Chambert et al., 2017](#chambert) used how often a detector fired, and [Rhinehart et al., 2022](#rhinehart) used its raw scores in place of a yes or no. [Dorazio et al., 2006](#dorazio) modelled many species together.

**What we took.** The dynamic model, false positives, and raw scores.
**What we added.** A hidden health state for every sensor in every survey, judged for each species only from the *others* at that place. Under injected faults, the error score (log loss, lower is better):

| Fault | Full model | Without roll call | Without raw scores |
| --- | --- | --- | --- |
| Clean | 0.186 | 0.186 | 0.192 |
| Muted | 0.235 | 0.284 | 0.247 |
| Partly muted | 0.222 | 0.236 | not tested |
| High notes lost | 0.244 | 0.281 | not tested |
| Slow decay | 0.218 | 0.234 | not tested |
| False alarms | 0.279 | 0.321 | not tested |
| Firmware unlogged | 0.208 | 0.212 | not tested |
| Firmware unknown | 0.186 | 0.186 | not tested |

## 8. Separating real change from changing effort

[Hill, 2011](#hill) is the closest ancestor of roll call: it measures recording effort by the share of common "benchmark" species that were reported. [Phillips et al., 2009](#phillips) corrected maps in the same spirit, using records of similar species as the background. [Isaac et al., 2014](#isaac) compared methods for citizen-science trends and warned that simple ones mislead. [Hurlbert, 1971](#hurlbert) and [Gotelli and Colwell, 2001](#gotelli) gave the correction for uneven sampling that we use on the map.

**What we added.** Hill's correction works on map cells over whole time periods. We bring it down to a single sensor in a single survey, let it carry doubt and not only a correction factor, and separate a deaf sensor from one that raises false alarms. We then replay history with effort and firmware held still and divide the difference between causes by Shapley values, after [Lundberg and Lee, 2017](#shap).

**The same bias in the real Nilgiris.** In 516,160 public records, the number of species reported per map cell follows the number of records closely (rank correlation 0.79). With effort made equal, the link vanishes (0.01).

## 9. Where to look next

[Howard, 1966](#howard) gave the rule: information is worth the mistakes it is expected to prevent, and nothing if it could not change a decision. [Canessa et al., 2015](#canessa) brought it to applied ecology.

**What we took.** The expected value of sample information, which allows for a visit that misses an animal.
**What we added.** It is worked out over our 16 possible histories of each species at each site, so a visit today counts for what it says about a loss in the past, and the plan is made again after every reviewed result. In simulated visits to 60 confirmed sites with hidden labels, 30 units corrected 53 weighted mistakes. Planning by doubt alone corrected 43, and visiting the largest raw declines 35.

## 10. The Nilgiris and the Western Ghats

[Ramesh et al., 2023](#ramesh) recorded restored and natural forest in the Western Ghats and found that birds told the sites apart where total sound did not, which argues for naming species over summing noise. [Arasumani et al., 2018](#arasumani) measured how plantations replaced two-thirds of the montane grassland in the nearby Palani Hills, the kind of change that makes real local losses likely. [Ross et al., 2023](#ross) asks for recorders to answer basic ecological questions and not only to raise alerts.

## 11. Honest confidence

[Guo et al., 2017](#guo) showed that modern networks are overconfident and that a single temperature repairs much of it. [Benjamini and Hochberg, 1995](#bh) controls the share of false discoveries when many tests are made at once. We fit one sharpness value per sense on calibration recordists, and test habitat links with false-discovery control.

## What is new here, and what is not

| Claim | Status |
| --- | --- |
| Perch 2, BioCLIP 2, MegaDetector, HDBSCAN, occupancy models | Earlier work, used as published |
| Rival names, nearest neighbour, few-shot examples | Earlier ideas, adapted and measured |
| Sensor health from the other species, per survey, with doubt | An extension of [Hill, 2011](#hill) that we did not find elsewhere |
| Subtracting explained patches from an exactly additive embedding | We did not find this elsewhere |
| Recogniser hit rates setting how much silence is worth | A direct join of sections 1 and 7 that we did not find in one system |

"Did not find" means exactly that. This survey was done during the hackathon, in hours, and it is not exhaustive.

## References

- <a id="psd"></a>Alex Andonian, Shixing Chen, Raffay Hamid (2022). Robust Cross-Modal Representation Learning with Progressive Self-Distillation. *CVPR*. <https://doi.org/10.1109/cvpr52688.2022.01594>
- <a id="arasumani"></a>M. Arasumani, Danish Khan, Arundhati Abin Das et al. (2018). Not seeing the grass for the trees: Timber plantations and agriculture shrink tropical montane grassland by two-thirds over four decades in the Palani Hills, a Western Ghats Sky Island. *PLoS ONE*. <https://doi.org/10.1371/journal.pone.0190003>
- <a id="terra"></a>Sara Beery, Grant Van Horn, Pietro Perona (2018). Recognition in Terra Incognita. *Lecture Notes in Computer Science*. <https://doi.org/10.1007/978-3-030-01270-0_28>
- <a id="mega"></a>Sara Beery, Dan Morris, Siyu Yang (2019). Efficient Pipeline for Camera Trap Image Review. *arXiv*. <https://doi.org/10.48550/arxiv.1907.06772>
- <a id="openmax"></a>Abhijit Bendale, Terrance E. Boult (2016). Towards Open Set Deep Networks. *CVPR*. <https://doi.org/10.1109/cvpr.2016.173>
- <a id="bh"></a>Yoav Benjamini, Yosef Hochberg (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society Series B (Statistical Methodology)*. <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>
- <a id="whale"></a>Andrea Burns, Lauren Harrell, Bart van Merriënboer et al. (2025). Perch 2.0 transfers 'whale' to underwater tasks. *arXiv*. <https://doi.org/10.48550/arxiv.2512.03219>
- <a id="hdbscan"></a>Ricardo J. G. B. Campello, Davoud Moulavi, Jörg Sander (2013). Density-Based Clustering Based on Hierarchical Density Estimates. *Lecture Notes in Computer Science*. <https://doi.org/10.1007/978-3-642-37456-2_14>
- <a id="canessa"></a>Stefano Canessa, Gurutzeta Guillera-Arroita, José J. Lahoz-Monfort et al. (2015). When do we need more data? A primer on calculating the value of information for applied ecologists. *Methods in Ecology and Evolution*. <https://doi.org/10.1111/2041-210x.12423>
- <a id="dino"></a>Mathilde Caron, Hugo Touvron, Ishan Misra et al. (2021). Emerging Properties in Self-Supervised Vision Transformers. *IEEE/CVF International Conference on Computer Vision (ICCV)*. <https://doi.org/10.1109/iccv48922.2021.00951>
- <a id="chambert"></a>Thierry Chambert, J. Hardin Waddle, David A W Miller et al. (2017). A new framework for analysing automated acoustic species detection data: Occupancy estimation and optimization of recordings post‐processing. *Methods in Ecology and Evolution*. <https://doi.org/10.1111/2041-210x.12910>
- <a id="denton"></a>Tom Denton, Scott Wisdom, John R. Hershey (2022). Improving Bird Classification with Unsupervised Sound Separation. *IEEE International Conference on Acoustics Speech and Signal Processing*. <https://doi.org/10.1109/icassp43922.2022.9747202>
- <a id="dorazio"></a>Robert M. Dorazio, Jeffrey Andrew Royle, Bo Söderström et al. (2006). Estimating species richness and accumulation by modeling species occurrence and detectability. *Ecology*. <https://doi.org/10.1890/0012-9658(2006)87[842:esraab]2.0.co;2>
- <a id="ghani"></a>Burooj Ghani, Tom Denton, Stefan Kahl et al. (2023). Global birdsong embeddings enable superior transfer learning for bioacoustic classification. *Scientific Reports*. <https://doi.org/10.1038/s41598-023-49989-z>
- <a id="gotelli"></a>Nicholas J. Gotelli, Robert K. Colwell (2001). Quantifying biodiversity: procedures and pitfalls in the measurement and comparison of species richness. *Ecology Letters*. <https://doi.org/10.1046/j.1461-0248.2001.00230.x>
- <a id="bioclip2"></a>Jianyang Gu, Samuel Stevens, Elizabeth G Campolongo et al. (2025). BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning. *NeurIPS*. <https://doi.org/10.52202/085713-3436>
- <a id="guo"></a>Chuan Guo, Geoff Pleiss, Yu Sun et al. (2017). On Calibration of Modern Neural Networks. *International Conference on Machine Learning*. <https://doi.org/10.48550/arxiv.1706.04599>
- <a id="msp"></a>Dan Hendrycks, Kevin Gimpel (2016). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. *arXiv*. <https://doi.org/10.48550/arxiv.1610.02136>
- <a id="pw"></a>Andres Hernandez, Zhongqi Miao, Luisa Vargas et al. (2024). Pytorch-Wildlife: A Collaborative Deep Learning Framework for Conservation. *arXiv*. <https://doi.org/10.48550/arxiv.2405.12930>
- <a id="hill"></a>Mark O. Hill (2011). Local frequency as a key to interpreting species occurrence data when recording effort is not known. *Methods in Ecology and Evolution*. <https://doi.org/10.1111/j.2041-210x.2011.00146.x>
- <a id="howard"></a>Ronald A. Howard (1966). Information Value Theory. *IEEE Transactions on Systems Science and Cybernetics*. <https://doi.org/10.1109/tssc.1966.300074>
- <a id="hurlbert"></a>Stuart H. Hurlbert (1971). The Nonconcept of Species Diversity: A Critique and Alternative Parameters. *Ecology*. <https://doi.org/10.2307/1934145>
- <a id="isaac"></a>Nick J. B. Isaac, Arco J. Van Strien, Tom A. August et al. (2014). Statistics for citizen science: extracting signals of change from noisy ecological data. *Methods in Ecology and Evolution*. <https://doi.org/10.1111/2041-210x.12254>
- <a id="neglabel"></a>Xue Jiang, Feng Liu, Zhen Fang et al. (2024). Negative Label Guided OOD Detection with Pretrained Vision-Language Models. *International Conference on Learning Representations*. <https://doi.org/10.48550/arxiv.2403.20078>
- <a id="birdnet"></a>Stefan Kahl, Connor M. Wood, Maximilian Eibl et al. (2021). BirdNET: A deep learning solution for avian diversity monitoring. *Ecological Informatics*. <https://doi.org/10.1016/j.ecoinf.2021.101236>
- <a id="shap"></a>Scott M. Lundberg, Su‐In Lee (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*. <https://doi.org/10.48550/arxiv.1705.07874>
- <a id="occ1"></a>Darryl I. MacKenzie, James David Nichols, Gideon B. Lachman et al. (2002). Estimating site occupancy rates when detection probabilities are less than one. *Ecology*. <https://doi.org/10.1890/0012-9658(2002)083[2248:esorwd]2.0.co;2>
- <a id="occ2"></a>Darryl I. MacKenzie, James David Nichols, James E. Hines et al. (2003). Estimating site occupancy, colonization, and local extinction when a species is detected imperfectly. *Ecology*. <https://doi.org/10.1890/02-3090>
- <a id="perch2"></a>Bart van Merriënboer, Vincent Dumoulin, Jenny Hamer et al. (2025). Perch 2.0: The Bittern Lesson for Bioacoustics. *arXiv*. <https://doi.org/10.48550/arxiv.2508.04665>
- <a id="miller"></a>David A W Miller, James David Nichols, Brett T. McClintock et al. (2011). Improving occupancy estimation when two types of observational error occur: non-detection and species misidentification. *Ecology*. <https://doi.org/10.1890/10-1396.1>
- <a id="mcm"></a>Yifei Ming, Ziyang Cai, Jiuxiang Gu et al. (2022). Delving into Out-Of-Distribution Detection with Vision-Language Representations. *NeurIPS*. <https://doi.org/10.52202/068431-2543>
- <a id="phillips"></a>Steven J. Phillips, Miroslav Dudík, Jane Elith et al. (2009). Sample selection bias and presence‐only distribution models: implications for background and pseudo‐absence data. *Ecological Applications*. <https://doi.org/10.1890/07-2153.1>
- <a id="ramesh"></a>Vijay Ramesh, Priyanka Hariharan, V.A. Akshay et al. (2023). Using passive acoustic monitoring to examine the impacts of ecological restoration on faunal biodiversity in the Western Ghats. *Biological Conservation*. <https://doi.org/10.1016/j.biocon.2023.110071>
- <a id="birdset"></a>Lukas Rauch, Raphael Schwinger, Moritz Wirth et al. (2024). BirdSet: A Large-Scale Dataset for Audio Classification in Avian Bioacoustics. *arXiv*. <https://doi.org/10.48550/arxiv.2403.10380>
- <a id="rhinehart"></a>Tessa A. Rhinehart, Daniel Turek, Justin A. Kitzes (2022). A continuous‐score occupancy model that incorporates uncertain machine learning output from autonomous biodiversity surveys. *Methods in Ecology and Evolution*. <https://doi.org/10.1111/2041-210x.13905>
- <a id="ross"></a>Samuel R. P.‐J. Ross, Darren P. O’Connell, Jessica L. Deichmann et al. (2023). Passive acoustic monitoring provides a fresh perspective on fundamental ecological questions. *Functional Ecology*. <https://doi.org/10.1111/1365-2435.14275>
- <a id="royle"></a>Jeffrey Andrew Royle, William A. Link (2006). Generalized site occupancy models allowing for false positive and false negative errors. *Ecology*. <https://doi.org/10.1890/0012-9658(2006)87[835:gsomaf]2.0.co;2>
- <a id="scheirer"></a>Walter J. Scheirer, Anderson De Rezende Rocha, Amir Sapkota et al. (2012). Toward Open Set Recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence*. <https://doi.org/10.1109/tpami.2012.256>
- <a id="proto"></a>Jake Snell, Kevin Swersky, Richard S. Zemel (2017). Prototypical Networks for Few-shot Learning. *NeurIPS*. <https://doi.org/10.48550/arxiv.1703.05175>
- <a id="bioclip"></a>Samuel Stevens, Jiaman Wu, Matthew J Thompson et al. (2024). BioCLIP: A Vision Foundation Model for the Tree of Life. *CVPR*. <https://doi.org/10.1109/cvpr52733.2024.01836>
- <a id="stowell"></a>Dan Stowell (2022). Computational bioacoustics with deep learning: a review and roadmap. *PeerJ*. <https://doi.org/10.7717/peerj.13152>
- <a id="knn"></a>Yiyou Sun, Yifei Ming, Xiaojin Zhu et al. (2022). Out-of-Distribution Detection with Deep Nearest Neighbors. *International Conference on Machine Learning*. <https://doi.org/10.48550/arxiv.2204.06507>
- <a id="tuia"></a>Devis Tuia, Benjamin Kellenberger, Sara Beery et al. (2022). Perspectives in machine learning for wildlife conservation. *Nature Communications*. <https://doi.org/10.1038/s41467-022-27980-y>
- <a id="vaze"></a>Sagar Vaze, Kai Han, Andrea Vedaldi et al. (2022). Open-Set Recognition: a Good Closed-Set Classifier is All You Need?. *ICLR*. <https://doi.org/10.48550/arxiv.2110.06207>
- <a id="gcd"></a>Sagar Vaze, Kai Han, Andrea Vedaldi et al. (2022). Generalized Category Discovery. *CVPR*. <https://doi.org/10.1109/cvpr52688.2022.00734>
- <a id="mixit"></a>Scott Wisdom, Efthymios Tzinis, Hakan Erdoğan et al. (2020). Unsupervised Sound Separation Using Mixture Invariant Training. *NeurIPS*. <https://doi.org/10.48550/arxiv.2006.12701>
- <a id="wise"></a>Mitchell Wortsman, Gabriel Ilharco, Jong Wook Kim et al. (2022). Robust fine-tuning of zero-shot models. *CVPR*. <https://doi.org/10.1109/cvpr52688.2022.00780>
- <a id="tip"></a>Renrui Zhang, Wei Zhang, Rongyao Fang et al. (2022). Tip-Adapter: Training-Free Adaption of CLIP for Few-Shot Classification. *Lecture Notes in Computer Science*. <https://doi.org/10.1007/978-3-031-19833-5_29>
