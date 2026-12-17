import os, sys, time
import pyarrow.dataset as ds, pyarrow.fs as pafs, pyarrow.compute as pc, pyarrow.parquet as pq
from urllib.parse import urlparse
REL = "2026-12-16.0"
BB = (31.10, 29.90, 31.45, 30.15)  # Greater Cairo + Giza
p = urlparse(os.environ.get("HTTPS_PROXY") or os.environ["https_proxy"])
fs = pafs.S3FileSystem(anonymous=True, region="us-west-2",
                       proxy_options={"scheme": p.scheme, "host": p.hostname, "port": p.port,
                                      **({"username": p.username, "password": p.password} if p.username else {})})
T = {"divisions": ("divisions", "division", ["id", "names", "subtype", "class"]),
     "places": ("places", "place", ["id", "names", "basic_category", "taxonomy", "confidence", "operating_status"]),
     "streets": ("transportation", "segment", ["names", "class", "subtype"])}
for k in sys.argv[1:]:
    th, ty, cols = T[k]
    d = ds.dataset(f"overturemaps-us-west-2/release/{REL}/theme={th}/type={ty}/", filesystem=fs, format="parquet")
    g = lambda s: pc.field(("bbox", s))
    f = (g("xmin") > BB[0]) & (g("xmax") < BB[2]) & (g("ymin") > BB[1]) & (g("ymax") < BB[3])
    t0 = time.time()
    tab = d.to_table(columns=cols, filter=f)
    pq.write_table(tab, f"{k}.parquet")
    print(k, tab.num_rows, round(time.time() - t0), "s", flush=True)
