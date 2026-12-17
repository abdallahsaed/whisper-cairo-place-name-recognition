import re
# canonical -> list of regex variants (case-insensitive, word-bounded)
PLACES = {
 # cities / regions
 "Cairo":[r"cairo"], "Giza":[r"gizah?", r"el[- ]giza"], "Luxor":[r"luxor"], "Aswan":[r"aswan", r"assuan"],
 "Alexandria":[r"alexandria"], "Sharm El Sheikh":[r"sharm(?: el[- ]?sheikh?)?", r"sharm[- ]el[- ]shaikh", r"sharm[- ]al[- ]sheikh"],
 "Hurghada":[r"hurghada", r"hurgada", r"ghardaqa"], "Dahab":[r"dahab"], "Marsa Alam":[r"marsa[- ]alam"], "El Gouna":[r"el[- ]?gouna"],
 "Safaga":[r"safaga"], "Quseir":[r"(?:el[- ])?quseir", r"qusair", r"kosseir"], "Taba":[r"taba"], "Nuweiba":[r"nuweiba"],
 "Saint Catherine":[r"(?:saint|st\.?) catherine'?s?(?: monastery)?"], "Mount Sinai":[r"mount sinai", r"jebel musa", r"mt\.? sinai"],
 "Sinai":[r"sinai"], "Suez":[r"suez"], "Port Said":[r"port[- ]said"], "Ismailia":[r"ismailia", r"ismailiya"],
 "Damietta":[r"damietta"], "Rosetta/Rashid":[r"rosetta", r"rashid city"], "Mansoura":[r"mansoura", r"mansura"],
 "Tanta":[r"tanta"], "Zagazig":[r"zagazig"], "Asyut":[r"asyut", r"assiut", r"assiout"], "Minya":[r"minya", r"minia"],
 "Sohag":[r"sohag"], "Qena":[r"qena", r"kena"], "Faiyum":[r"fayoum", r"faiyum", r"fayum", r"fayyum"], "Beni Suef":[r"beni[- ]suef"],
 "El Alamein":[r"(?:el[- ])?alamein"], "Marsa Matruh":[r"marsa[- ]matr[ou]u?h", r"mersa[- ]matruh"], "Siwa":[r"siwa"],
 "Kharga":[r"kharga"], "Dakhla Oasis":[r"dakhla oasis"], "Farafra":[r"farafra"], "Bahariya":[r"bahariya", r"bahariyya"],
 "White Desert":[r"white desert"], "Wadi El Hitan":[r"wadi[- ]el[- ]hitan", r"whale valley"], "Wadi Natrun":[r"wadi[- ]n[ae]trun"],
 "Ras Mohammed":[r"ras[- ]moh?amm?ed"], "Naama Bay":[r"naama bay"], "Sahl Hasheesh":[r"sahl[- ]hashee?sh"], "Makadi":[r"makadi"],
 "Soma Bay":[r"soma bay"], "El Tor":[r"el[- ]tor"], "Ain Sokhna":[r"(?:ain )?sokhna"], "New Administrative Capital":[r"new administrative capital"],
 # ancient sites / Upper Egypt
 "Karnak":[r"karnak"], "Valley of the Kings":[r"valley of the kings"], "Valley of the Queens":[r"valley of the queens"],
 "Deir el-Bahari":[r"deir[- ]el[- ]bahari", r"deir[- ]el[- ]medina"], "Hatshepsut Temple":[r"hatshepsut'?s? temple", r"temple of hatshepsut"],
 "Colossi of Memnon":[r"colossi of memnon"], "Abu Simbel":[r"abu[- ]?simbel"], "Philae":[r"philae"], "Edfu":[r"edfu"],
 "Kom Ombo":[r"kom[- ]ombo"], "Esna":[r"esna"], "Dendera":[r"dendera", r"denderah"], "Abydos":[r"abydos"], "Amarna":[r"(?:tell? )?(?:el[- ])?amarna"],
 "Saqqara":[r"saqqara", r"sakkara", r"saqqarah", r"sakkarah"], "Dahshur":[r"dahshur", r"dashur"], "Meidum":[r"meidum", r"maidum"],
 "Memphis (Egypt)":[r"memphis"], "Thebes":[r"thebes"], "Great Pyramid":[r"great pyramids?(?: of giza)?", r"pyramids of giza"],
 "Sphinx":[r"(?:great )?sphinx"], "Elephantine":[r"elephantine"], "Aswan High Dam":[r"aswan (?:high )?dam", r"high dam"],
 "Lake Nasser":[r"lake nasser"], "Kitchener's Island":[r"kitchener'?s island"], "Gharb Soheil":[r"gharb[- ]s[eo]hh?eil"],
 "Nilometer":[r"nilometer"], "Luxor Temple":[r"luxor temple"], "Medinet Habu":[r"medinet[- ]habu"], "Ramesseum":[r"ramesseum"],
 "Tanis":[r"tanis"], "Bubastis":[r"bubastis"], "Heracleion":[r"heracleion", r"thonis"],
 # Cairo districts / neighbourhoods
 "Zamalek":[r"zamalek"], "Maadi":[r"maadi", r"ma'adi"], "Heliopolis":[r"heliopolis", r"masr el[- ]gedida"], "Tahrir":[r"tahrir"],
 "Garden City (Cairo)":[r"garden city"], "Dokki":[r"dokki", r"doqqi"], "Mohandessin":[r"mohandess?in", r"mohandeseen"], "Agouza":[r"agouza"],
 "Nasr City":[r"nasr city", r"madinat nasr"], "New Cairo":[r"new cairo"], "Fifth Settlement":[r"fifth settlement", r"5th settlement", r"tagamo3?"],
 "Sheikh Zayed":[r"sheikh zayed city", r"el[- ]sheikh zayed"], "6th of October City":[r"(?:6th|sixth) of october(?: city)?", r"october city"],
 "Shubra":[r"shubra", r"shoubra"], "Imbaba":[r"imbaba"], "Mokattam":[r"mokattam", r"muqattam"], "Manshiyat Naser":[r"manshiyat nas[se]r", r"garbage city"],
 "Sayeda Zeinab":[r"sayy?eda zeinab", r"sayyida zaynab"], "Abbassia":[r"abbass?ia", r"abbasiya"], "Ramses Square/Station":[r"ramses (?:square|station)", r"ramsis"],
 "Ataba":[r"ataba"], "Bulaq":[r"bulaq", r"boulaq"], "Helwan":[r"helwan"], "Ain Shams":[r"ain[- ]shams"], "Matareya":[r"matareya", r"matariya"],
 "Rehab":[r"rehab city", r"el[- ]rehab"], "Madinaty":[r"madinaty"], "Gezira":[r"gezira"], "Manial/Roda":[r"manial", r"roda island", r"rhoda island"],
 "Fustat":[r"fustat"], "Coptic Cairo":[r"coptic cairo", r"old cairo"], "Islamic Cairo":[r"islamic cairo", r"historic cairo"],
 "Downtown Cairo":[r"downtown cairo", r"wust el[- ]balad", r"wust al[- ]balad"], "Giza Plateau":[r"giza plateau"],
 "Qasr El Nil":[r"qasr el[- ]nil", r"kasr el[- ]nil"], "Talaat Harb":[r"talaat harb"], "Corniche":[r"corniche"],
 # Cairo landmarks
 "Khan El Khalili":[r"khan (?:el|al)[- ]?khalili", r"khan khalili", r"khan el[- ]khalili"], "Al-Azhar":[r"al[- ]?azhar", r"el[- ]azhar", r"azhar park"],
 "Cairo Citadel":[r"citadel of saladin", r"saladin citadel", r"cairo citadel", r"salah el[- ]din citadel"],
 "Muhammad Ali Mosque":[r"(?:muhammad|mohamm?ed) ali mosque", r"alabaster mosque"], "Ibn Tulun Mosque":[r"ibn tulun"], "Sultan Hassan Mosque":[r"sultan hass?an"],
 "Hanging Church":[r"hanging church"], "City of the Dead":[r"city of the dead"], "Al-Muizz Street":[r"(?:al|el)[- ]muizz", r"muizz street"],
 "Bab Zuweila":[r"bab zuw[ae]yl?a"], "Egyptian Museum":[r"egyptian museum"], "Grand Egyptian Museum":[r"grand egyptian museum"],
 "Cairo Tower":[r"cairo tower"], "Baron Empain Palace":[r"baron (?:empain )?palace"], "Abdeen Palace":[r"abdeen palace", r"abdin palace"],
 "Al-Hussein":[r"(?:al|el)[- ]hussein mosque", r"hussein square"], "Wekalet El Ghouri":[r"wekalet el[- ]ghouri", r"al[- ]ghouri"],
 "Cairo Opera House":[r"cairo opera house"], "Cairo Airport":[r"cairo (?:international )?airport"],
 # Alexandria landmarks
 "Bibliotheca Alexandrina":[r"bibliotheca alexandrina", r"library of alexandria"], "Qaitbay Citadel":[r"qait ?bay", r"kait ?bey", r"qaitbey"],
 "Montaza":[r"montaz[ae]h?"], "Pompey's Pillar":[r"pompey'?s pillar"], "Kom El Shoqafa":[r"kom el[- ]sho?qafa", r"catacombs of kom"], "Stanley Bridge":[r"stanley bridge"],
 # generic
 "Nile":[r"nile"], "Red Sea":[r"red sea"], "Western Desert":[r"western desert"], "Nile Delta":[r"nile delta"],
}
# names that are frequently non-Egyptian in English text: count only with Egypt context
AMBIG = {"Alexandria","Memphis (Egypt)","Thebes","Corniche","Garden City (Cairo)","Taba","Tanta","Esna","Qena","Minya","Kharga","Sinai","Rehab",
         "Nile","Red Sea","Sphinx","Gezira","Tanis","Montaza","Ataba","Makadi","Abbassia","Al-Azhar","Ramses Square/Station","Sharm El Sheikh",
         "Western Desert","Sultan Hassan Mosque","Aswan High Dam","Baron Empain Palace","Amarna","El Tor","Quseir","Ain Sokhna","Dahab","Siwa","Suez","Luxor","Philae","Abydos","Cairo"}
EGYPT_CTX = re.compile(r"\b(egypt|egyptian|egyptians|cairo|giza|nile|pharaoh|pharaohs|pyramids?|luxor|aswan|masr|misr)\b", re.I)
_parts=[]; NAMES=[]
for i,(k,vs) in enumerate(PLACES.items()):
    _parts.append("(?P<g%d>%s)"%(i,"|".join(vs))); NAMES.append(k)
RX = re.compile(r"(?<![\w'])(?:%s)(?![\w])"%"|".join(_parts), re.I)
def find(text):
    out=[]
    for m in RX.finditer(text):
        for k,v in m.groupdict().items():
            if v is not None: out.append((NAMES[int(k[1:])], v)); break
    return out

# ---- fast prefilter: longest literal letter-run (>=4 chars, or full if shorter) of each variant
import ahocorasick
def _anchor(v):
    runs=re.findall(r"[a-z0-9']+", re.sub(r"\(\?:[^)]*\)\??|\[[^\]]*\]\??|.\?","#",v))
    runs=[r for r in runs if len(r)>=3] or re.findall(r"[a-z0-9]+",v)
    return max(runs,key=len)
ANCHORS=set(_anchor(v) for vs in PLACES.values() for v in vs)
_A=ahocorasick.Automaton()
for a in ANCHORS: _A.add_word(a,a)
_A.make_automaton()
def maybe(text_lower):
    for _ in _A.iter(text_lower): return True
    return False
def find_fast(text):
    return find(text) if maybe(text.lower()) else []
