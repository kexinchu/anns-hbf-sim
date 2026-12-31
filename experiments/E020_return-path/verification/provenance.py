"""Verify all E020 run source/data/raw hashes. Alternate code must have a saved snapshot."""
from budget import *
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def provenance(names):
    known={}
    snapshots={digest(p):p for p in (E/"configs/versions").glob("*") if p.is_file()}
    for rid in names:
        run=E/"results"/rid
        m=manifest(run)
        assert m["experiment_id"]=="E020" and m["run_id"]==rid
        assert m["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
        assert m["working_directory"]==str(ROOT)
        assert m["created_at"]<=m["started_at"]<=m["finished_at"]
        paths={str(p.relative_to(ROOT)) for p in (run/"raw").iterdir() if p.is_file()}
        assert paths==set(m["raw_sha256"])
        for kind,table in (("code",m["source_versions"]["sha256"]),("dataset",m["dataset"]["sha256"]),("raw",m["raw_sha256"])):
            for filename,h in table.items():
                q=ROOT/filename
                if q not in known:known[q]=digest(q)
                if known[q]!=h:
                    assert kind=="code" and h in snapshots,(rid,kind,filename,h)
                    known[snapshots[h]]=h
        if rid.startswith("gpu"):
            image,size,mtime=m["environment"]["fixture"]
            state=(ROOT/image).stat()
            assert (state.st_size,state.st_mtime_ns)==(size,mtime)
        if rid.startswith(("primary","detail")):
            assert "gpu-002" in m["command"] and "gpu-001" not in m["command"]
        print("PASS",rid,len(paths),"raw artifacts",flush=True)
    print("PASS",len(names),"runs",len(known),"distinct SHA-256 files")
if __name__=="__main__":
    provenance(sys.argv[1:] or sorted(p.name for p in (E/"results").iterdir() if (p/"run.json").exists()))
