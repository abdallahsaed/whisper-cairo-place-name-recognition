import pandas as pd, pyarrow.parquet as pq, io, os, soundfile as sf, librosa, numpy as np, sys
from huggingface_hub import HfFileSystem
fs=HfFileSystem(); want=set(pd.read_csv("selection.csv").path); got=set(os.path.splitext(f)[0] for f in os.listdir("audio"))
want={w for w in want if os.path.splitext(w)[0] not in got}
W,NW=int(sys.argv[1]),int(sys.argv[2])
for k in range(W,138,NW):
    pass
    p=f"datasets/fixie-ai/common_voice_17_0/en/validated-{k:05d}-of-00138.parquet"
    for attempt in range(3):
        try:
            f=pq.ParquetFile(fs.open(p,block_size=1<<20)); break
        except Exception as e: print("retry",k,e,flush=True)
    for g in range(f.num_row_groups):
        paths=f.read_row_group(g,columns=["path"]).column(0).to_pylist()
        hit=[i for i,x in enumerate(paths) if os.path.basename(x) in want]
        if not hit: continue
        t=f.read_row_group(g,columns=["path","audio"]).to_pylist()
        for i in hit:
            a=t[i]["audio"]; y,sr=sf.read(io.BytesIO(a["bytes"])) if a.get("bytes") else (None,None)
            if y is None: continue
            if y.ndim>1: y=y.mean(1)
            y=librosa.resample(y.astype(np.float32),orig_sr=sr,target_sr=16000)
            name=os.path.splitext(os.path.basename(t[i]["path"]))[0]
            sf.write(f"audio/{name}.wav",y,16000); want.discard(os.path.basename(t[i]["path"]))
    print("file",k,"remaining",len(want),flush=True)
