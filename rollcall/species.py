"""What the system knows about each species. Elevation (m), habitat and activity are approximate field-guide
ranges, compiled by hand; they are used only to flag implausible answers, never to overrule strong evidence."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from species_list import SPECIES as _S

_E = """
nilgiri_laughingthrush|Leiothrichidae|1400|2600|shola|day
nilgiri_flycatcher|Muscicapidae|700|2600|shola,forest|day
black_orange_flycatcher|Muscicapidae|700|2600|shola,forest|day
red_whiskered_bulbul|Pycnonotidae|0|2300|garden,scrub,forest|day
white_cheeked_barbet|Megalaimidae|0|2000|forest,garden|day
malabar_whistling_thrush|Muscicapidae|0|2300|stream,forest|day
grey_junglefowl|Phasianidae|0|2400|forest,scrub|day
indian_peafowl|Phasianidae|0|1800|scrub,farmland,forest|day
racket_tailed_drongo|Dicruridae|0|1500|forest|day
malabar_grey_hornbill|Bucerotidae|0|1600|forest|day
puff_throated_babbler|Pellorneidae|0|1800|forest,scrub|day
indian_scimitar_babbler|Timaliidae|0|2400|forest,scrub|day
asian_koel|Cuculidae|0|1500|garden,farmland|day
orange_minivet|Campephagidae|0|2100|forest|day
crested_serpent_eagle|Accipitridae|0|2200|forest|day
greenish_warbler|Phylloscopidae|0|2300|forest,garden|day
oriental_magpie_robin|Muscicapidae|0|1800|garden,forest|day
jungle_owlet|Strigidae|0|2000|forest,scrub|any
leopard|Felidae|0|2600|forest,scrub|night
tiger|Felidae|0|2600|forest,grassland|any
asian_elephant|Elephantidae|0|2400|forest,grassland|any
gaur|Bovidae|0|2600|forest,grassland|any
sambar|Cervidae|0|2600|forest,grassland|night
chital|Cervidae|0|1200|scrub,grassland,forest|day
muntjac|Cervidae|0|2500|forest|any
sloth_bear|Ursidae|0|2000|scrub,forest|night
bonnet_macaque|Cercopithecidae|0|2100|garden,forest,scrub|day
malabar_giant_squirrel|Sciuridae|100|2300|forest|day
wild_boar|Suidae|0|2500|forest,farmland,scrub|any
crested_porcupine|Hystricidae|0|2400|scrub,forest|night
nilgiri_langur|Cercopithecidae|300|2600|shola,forest|day
wayanad_bush_frog|Rhacophoridae|300|1700|forest,farmland|night
malabar_gliding_frog|Rhacophoridae|300|1200|forest|night
common_toad|Bufonidae|0|2000|garden,farmland,forest|night
common_tree_frog|Rhacophoridae|0|1500|garden,farmland|night
bicoloured_frog|Ranidae|0|1200|stream,forest|any
fungoid_frog|Ranidae|0|1000|forest,farmland|night
bullfrog|Dicroglossidae|0|1500|farmland,grassland|night
nilgiri_sholakili|Muscicapidae|900|2600|shola|day
malabar_trogon|Trogonidae|0|1800|forest|day
great_hornbill|Bucerotidae|300|1600|forest|day
indian_pitta|Pittidae|0|1700|forest,scrub|day
dhole|Canidae|0|2400|forest,grassland|day
lion_tailed_macaque|Cercopithecidae|300|1300|forest|day
nilgiri_tahr|Bovidae|1200|2600|grassland,shola|day
star_eyed_bush_frog|Rhacophoridae|1500|2600|shola|night
glandular_bush_frog|Rhacophoridae|500|1500|forest,farmland|night
ornate_narrow_mouthed_frog|Microhylidae|0|1800|farmland,scrub|night
"""
_X = {r.split("|")[0]: r.split("|")[1:] for r in _E.strip().splitlines()}
SPECIES = [{**s, "family": _X[s["code"]][0], "low": int(_X[s["code"]][1]), "high": int(_X[s["code"]][2]), "habitat": _X[s["code"]][3].split(","), "active": _X[s["code"]][4]} for s in _S]
INFO = {s["code"]: s for s in SPECIES}
KNOWN = [s["code"] for s in SPECIES if s["role"] == "known"]
STRANGERS = [s["code"] for s in SPECIES if s["role"] == "stranger"]
FAMILY = {"Leiothrichidae": "laughingthrushes", "Muscicapidae": "flycatchers and chats", "Rhacophoridae": "bush and tree frogs", "Cercopithecidae": "monkeys", "Bucerotidae": "hornbills", "Bovidae": "wild cattle, goats and antelope", "Cervidae": "deer", "Felidae": "cats", "Phasianidae": "pheasants and fowl", "Ranidae": "true frogs", "Accipitridae": "eagles and hawks", "Bufonidae": "toads", "Campephagidae": "minivets and cuckooshrikes", "Canidae": "dogs", "Cuculidae": "cuckoos", "Dicroglossidae": "fork-tongued frogs", "Dicruridae": "drongos", "Elephantidae": "elephants", "Hystricidae": "porcupines", "Megalaimidae": "barbets", "Microhylidae": "narrow-mouthed frogs", "Pellorneidae": "ground babblers", "Phylloscopidae": "leaf warblers", "Pittidae": "pittas", "Pycnonotidae": "bulbuls", "Sciuridae": "squirrels", "Strigidae": "owls", "Suidae": "pigs", "Timaliidae": "babblers", "Trogonidae": "trogons", "Ursidae": "bears"}


def ecology(code, elevation=None, hour=None, habitat=None):
    """Bounded plausibility: returns (log weight between about -2.3 and 0, reasons)."""
    s, lw, why = INFO[code], 0., []
    if elevation is not None:
        gap = max(s["low"] - elevation, elevation - s["high"], 0)
        if gap > 0: lw -= min(1.6, gap / 350); why.append(f"{elevation:.0f} m is {gap:.0f} m outside its usual {s['low']}-{s['high']} m")
    if hour is not None and s["active"] != "any":
        night = hour < 5.5 or hour >= 19
        if night != (s["active"] == "night"): lw -= .5; why.append(f"usually active by {s['active']}, recorded at {int(hour):02d}:00")
    if habitat and habitat not in s["habitat"]: lw -= .4; why.append(f"{habitat} is not its usual habitat ({', '.join(s['habitat'])})")
    return max(lw, -2.3), why
