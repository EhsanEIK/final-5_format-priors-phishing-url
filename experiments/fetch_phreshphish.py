# Pulls only sha256/url/label/target/date columns from PhreshPhish parquet shards (skips HTML).
import pyarrow.parquet as pq, pyarrow as pa, sys
from huggingface_hub import HfFileSystem
fs = HfFileSystem(); base = "datasets/phreshphish/phreshphish/data/"
cols = ["sha256", "url", "label", "target", "date"]
tabs = []
for path in sorted(fs.ls(base, detail=False)):
    if not path.endswith(".parquet"): continue
    split = path.split("/")[-1].split("-")[0]
    with fs.open(path, "rb", block_size=2**20) as f:
        t = pq.ParquetFile(f).read(columns=cols)
    tabs.append(t.append_column("split", pa.array([split] * t.num_rows)))
    print(path.split("/")[-1], t.num_rows, flush=True)
pq.write_table(pa.concat_tables(tabs), sys.argv[1])
