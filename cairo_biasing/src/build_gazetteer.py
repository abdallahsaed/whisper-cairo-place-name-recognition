"""Cairo English place-name gazetteer from Overture Maps (release 2026-12-16.0).
Overture divisions and road names are OpenStreetMap-derived; places (POIs) mix OSM with Meta/Microsoft sources.
Output: cairo_gazetteer.csv (name, kind, source_id). No test transcripts are read here."""
import re, pandas as pd
ASC = re.compile(r"[A-Za-z][A-Za-z0-9 .'\-]+")
def en(n):
    if not isinstance(n, dict): return None
    c = n.get('common'); d = dict(c) if c is not None else {}
    s = d.get('en') or n.get('primary')
    if not isinstance(s, str): return None
    s = re.sub(r"\s+", " ", s.replace("’", "'")).strip()
    return s if ASC.fullmatch(s) else None
TOUR = {'historic_site','museum','history_museum','art_museum','civilization_museum','modern_art_museum','science_museum',
        'monument','muslim_place_of_worship','palace','castle','fort','park','national_park','botanical_garden','zoo',
        'public_plaza','bridge','market','flea_market','night_market','cemetery','amusement_park','water_park','landmark_and_historical_building',
        'church_cathedral','christian_place_of_worship','synagogue','tourist_attraction'}
BAD = re.compile(r"\b(agency|nursery|services?|solutions|media|marketing|printing|housing|block|area \d|zone|district \d|plot|compound gate|parking|\d{2,})\b", re.I)
rows = []
d = pd.read_parquet('divisions.parquet')
for _, r in d[d.subtype.isin(['neighborhood','macrohood','locality','county','microhood'])].iterrows():
    rows.append((en(r.names), 'area', r.id))
p = pd.read_parquet('places.parquet')
p['cat'] = p.taxonomy.map(lambda t: t['primary'] if t is not None else None)
print(sorted(set(p.cat.dropna()) & TOUR))
for _, r in p[p.cat.isin(TOUR) & (p.confidence >= 0.6) & (p.operating_status.fillna('open') == 'open')].iterrows():
    rows.append((en(r.names), 'poi:' + r['cat'], r.id))
s = pd.read_parquet('streets.parquet')
s = s[s['class'].isin(['motorway','trunk','primary','secondary','tertiary'])]
for _, r in s.iterrows():
    rows.append((en(r.names), 'street', ''))
g = pd.DataFrame(rows, columns=['name','kind','source_id']).dropna()
g = g[(g.name.str.len() >= 4) & ~g.name.str.contains(BAD)]
g['key'] = g.name.str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.split().str.join(" ")
g = g.drop_duplicates('key').drop(columns='key')
g.to_csv('cairo_gazetteer.csv', index=False)
print(len(g)); print(g.kind.str.split(':').str[0].value_counts())
print(g.sample(30, random_state=3).to_string())
