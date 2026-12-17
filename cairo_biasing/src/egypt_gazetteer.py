"""Egypt gazetteer = Cairo gazetteer (Overture) + GeoNames Egyptian cities >= 15k people (geonamescache).
Independent of any evaluation transcript."""
import unicodedata, pandas as pd, geonamescache
fold = lambda s: unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().strip()
gc = geonamescache.GeonamesCache(min_city_population=15000)
eg = sorted({fold(c["name"]) for c in gc.get_cities().values() if c["countrycode"] == "EG"})
cairo = pd.read_csv("/home/user/cairo/cairo_gazetteer.csv")
g = pd.concat([cairo, pd.DataFrame({"name": eg, "kind": "city:geonames", "source_id": ""})]).drop_duplicates("name")
g.to_csv("/home/user/cairo/egypt_gazetteer.csv", index=False)
print(len(g), len(eg))
