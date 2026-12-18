import json, random, re, sys, pandas as pd
sys.path.insert(0, "/home/user/scout/code"); sys.path.insert(0, "/home/user/cairo/src")
from places import PLACES; import methods as M
rng = random.Random(20261218)
train_names = set()
for v in pd.read_csv("/home/user/lora/train/train_synth.csv").names: train_names |= set(json.loads(v))
fam = [re.sub(r"\s*\(.*\)", "", k).split("/")[0] for k in PLACES if k not in ("Nile", "Red Sea", "Western Desert", "Nile Delta", "Sinai", "Thebes", "Memphis (Egypt)", "Heracleion", "Tanis", "Bubastis", "Amarna")]
g = pd.read_csv("cairo_gazetteer.csv")
cairo_poi = g[g.kind.str.contains("historic|mosque|muslim|museum|christian|palace|park|plaza", regex=True)].name.tolist()
cairo_area = g[g.kind == "area"].name.tolist()
BAD = re.compile(r"\d|compound|building|neighbou?rhood|block|zone|district|sector|city \w$|residen|housing|mall|hall$|^area \w$|co-working|space|office|company|hotel|school|bank|gym|club", re.I)
extra = ['Al Darrasa', 'Bab El Nasr', 'Beit Al-Razzaz', 'Beit El Sehemy', 'Dubara Palace', 'El Megharbelin', 'Zawiyya Al-Hamra', 'Zenhom', 'Kafr Al Gabal', 'Arab Al Tawila', 'Al-Helmeya', 'Al-Maasara', "Taht Al-Raba'", 'Tomb of Meresankh III', 'Al Kawthar Mosque', 'Oman Square', 'West El Matareya', "Al-Rifa'i Mosque", 'Beshtak Palace', 'Al-Gawhara Palace', 'Sultan Barquq Mosque', 'Omar Makram Mosque', 'Ezbet El Nakhl']
names = list(dict.fromkeys(fam + extra))
unseen = [n for n in names if n not in train_names]
rng.shuffle(unseen)
test = set(unseen[:70]); trainp = [n for n in names if n not in test]
print(len(names), "names;", len(test), "test-only;", len(trainp), "train")
ONE = ["How do I get to {a} from here?", "Can you take me to {a}, please?", "How much is a taxi to {a}?", "Is {a} far from my hotel?",
       "What time does {a} open?", "I want to visit {a} tomorrow.", "Drop me at {a}, please.", "Is there a metro near {a}?",
       "We're staying close to {a}.", "Let's meet at {a} at seven.", "Is {a} crowded on Fridays?", "Which bus goes to {a}?"]
TWO = ["How long from {a} to {b}?", "Should we visit {a} or {b} first?", "Take me to {a}, then to {b}.", "Is {a} near {b}?"]
NEG = ["How much is this, please?", "Can I pay by card?", "Where is the nearest pharmacy?", "Please turn on the meter.",
       "Can you speak slowly, please?", "Is breakfast included?", "Where can I buy a SIM card?", "We need a table for four."]
THE = {"Sphinx","Great Pyramid","Egyptian Museum","Grand Egyptian Museum","Valley of the Kings","Valley of the Queens","Cairo Citadel","Cairo Tower","Hanging Church","City of the Dead","Corniche","White Desert","Colossi of Memnon","Aswan High Dam","Nilometer","Cairo Opera House","Cairo Airport","Giza Plateau","Hatshepsut Temple","Luxor Temple","Ramesseum","Bibliotheca Alexandrina","Qaitbay Citadel","Baron Empain Palace","Abdeen Palace","Muhammad Ali Mosque","Ibn Tulun Mosque","Sultan Hassan Mosque","Ramses Square"}
for i, t in enumerate(ONE + TWO): pass
F = lambda n: ("the " + n) if n in THE else n
rows = []
for sheet in range(1, 11):
    tl = rng.sample(sorted(test), 12); tr = rng.sample(trainp, 12)
    sents = []
    for i in range(10): sents.append((rng.choice(ONE).format(a=F(tl[i])), [tl[i]]))
    for i in range(10): sents.append((rng.choice(ONE).format(a=F(tr[i])), [tr[i]]))
    sents.append((rng.choice(TWO).format(a=F(tl[10]), b=F(tl[11])), [tl[10], tl[11]]))
    sents.append((rng.choice(TWO).format(a=F(tr[10]), b=F(tr[11])), [tr[10], tr[11]]))
    sents += [(s, []) for s in rng.sample(NEG, 3)]
    a, b = rng.sample(trainp, 2); sents += [(rng.choice(ONE).format(a=F(a)), [a]), (rng.choice(ONE).format(a=F(b)), [b])]
    a, b, c = rng.sample(sorted(test), 3); sents += [(rng.choice(ONE).format(a=F(x)), [x]) for x in (a, b, c)]
    rng.shuffle(sents)
    for j, (s, n) in enumerate(sents, 1):
        rows.append(dict(sheet=sheet, num=j, sentence=s, names=json.dumps(n), split_by_name="test" if n and all(x in test for x in n) else ("train" if n else "neg")))
d = pd.DataFrame(rows); d.to_csv("/mnt/project-files/recording_kit/sentences.csv", index=False)
pd.DataFrame({"name": sorted(test)}).to_csv("/mnt/project-files/recording_kit/heldout_test_names.csv", index=False)
print(d.split_by_name.value_counts())
for sh in range(1, 11):
    with open(f"/mnt/project-files/recording_kit/sheets/sheet_{sh:02d}.txt", "w") as f:
        f.write(f"Sheet {sh:02d}  -  read each sentence once, naturally, then pause 2 seconds.\n\n")
        for r in d[d.sheet == sh].itertuples(): f.write(f"{r.num:2d}. {r.sentence}\n")
