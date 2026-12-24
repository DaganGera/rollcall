"""Known species and the strangers that are never shown to any training step."""
# code, scientific name, common name, group, role
ROWS = """
nilgiri_laughingthrush|Montecincla cachinnans|Nilgiri laughingthrush|bird|known
nilgiri_flycatcher|Eumyias albicaudatus|Nilgiri flycatcher|bird|known
black_orange_flycatcher|Ficedula nigrorufa|Black-and-orange flycatcher|bird|known
red_whiskered_bulbul|Pycnonotus jocosus|Red-whiskered bulbul|bird|known
white_cheeked_barbet|Psilopogon viridis|White-cheeked barbet|bird|known
malabar_whistling_thrush|Myophonus horsfieldii|Malabar whistling thrush|bird|known
grey_junglefowl|Gallus sonneratii|Grey junglefowl|bird|known
indian_peafowl|Pavo cristatus|Indian peafowl|bird|known
racket_tailed_drongo|Dicrurus paradiseus|Greater racket-tailed drongo|bird|known
malabar_grey_hornbill|Ocyceros griseus|Malabar grey hornbill|bird|known
puff_throated_babbler|Pellorneum ruficeps|Puff-throated babbler|bird|known
indian_scimitar_babbler|Pomatorhinus horsfieldii|Indian scimitar babbler|bird|known
asian_koel|Eudynamys scolopaceus|Asian koel|bird|known
orange_minivet|Pericrocotus flammeus|Orange minivet|bird|known
crested_serpent_eagle|Spilornis cheela|Crested serpent eagle|bird|known
greenish_warbler|Phylloscopus trochiloides|Greenish warbler|bird|known
oriental_magpie_robin|Copsychus saularis|Oriental magpie-robin|bird|known
jungle_owlet|Glaucidium radiatum|Jungle owlet|bird|known
leopard|Panthera pardus|Leopard|mammal|known
tiger|Panthera tigris|Tiger|mammal|known
asian_elephant|Elephas maximus|Asian elephant|mammal|known
gaur|Bos gaurus|Gaur|mammal|known
sambar|Rusa unicolor|Sambar|mammal|known
chital|Axis axis|Chital|mammal|known
muntjac|Muntiacus muntjak|Indian muntjac|mammal|known
sloth_bear|Melursus ursinus|Sloth bear|mammal|known
bonnet_macaque|Macaca radiata|Bonnet macaque|mammal|known
malabar_giant_squirrel|Ratufa indica|Malabar giant squirrel|mammal|known
wild_boar|Sus scrofa|Wild boar|mammal|known
crested_porcupine|Hystrix indica|Indian crested porcupine|mammal|known
nilgiri_langur|Semnopithecus johnii|Nilgiri langur|mammal|known
wayanad_bush_frog|Pseudophilautus wynaadensis|Wayanad bush frog|amphibian|known
malabar_gliding_frog|Rhacophorus malabaricus|Malabar gliding frog|amphibian|known
common_toad|Duttaphrynus melanostictus|Common Asian toad|amphibian|known
common_tree_frog|Polypedates maculatus|Indian tree frog|amphibian|known
bicoloured_frog|Clinotarsus curtipes|Bicoloured frog|amphibian|known
fungoid_frog|Hydrophylax malabaricus|Fungoid frog|amphibian|known
bullfrog|Hoplobatrachus tigerinus|Indian bullfrog|amphibian|known
nilgiri_sholakili|Sholicola major|Nilgiri sholakili|bird|stranger
malabar_trogon|Harpactes fasciatus|Malabar trogon|bird|stranger
great_hornbill|Buceros bicornis|Great hornbill|bird|stranger
indian_pitta|Pitta brachyura|Indian pitta|bird|stranger
dhole|Cuon alpinus|Dhole|mammal|stranger
lion_tailed_macaque|Macaca silenus|Lion-tailed macaque|mammal|stranger
nilgiri_tahr|Nilgiritragus hylocrius|Nilgiri tahr|mammal|stranger
star_eyed_bush_frog|Raorchestes signatus|Star-eyed bush frog|amphibian|stranger
glandular_bush_frog|Raorchestes glandulosus|Glandular bush frog|amphibian|stranger
ornate_narrow_mouthed_frog|Microhyla ornata|Ornate narrow-mouthed frog|amphibian|stranger
"""
SPECIES = [dict(zip(("code", "sci", "common", "group", "role"), r.split("|"))) for r in ROWS.strip().splitlines()]
