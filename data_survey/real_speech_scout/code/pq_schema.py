import sys, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
fs=HfFileSystem()
for p in sys.argv[1:]:
    try:
        f=pq.ParquetFile(fs.open(p,block_size=1<<20))
        print(p, f.metadata.num_rows, f.metadata.num_row_groups, [ (n.name) for n in f.schema_arrow])
    except Exception as e: print(p,"ERR",str(e)[:150])
