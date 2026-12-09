from pathlib import Path
s=Path('/home/kec23008/hbf-retrieval-profile-2026-11-20/profile_retrieval.py').read_text().split("ref=np.load")[0]
exec(s)
run_cut(1,False);run_cut(1,False);print('top-k profile complete',flush=True)
