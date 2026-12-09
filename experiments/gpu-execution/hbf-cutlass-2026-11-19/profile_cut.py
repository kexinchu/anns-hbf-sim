from pathlib import Path
s=Path('bench_final.py').read_text().split('bestbn=json.load')[0];exec(s)
fuse=bool(int(os.environ.get('FUSE','0')));cfg=json.load(open('results_final.json'))['best']['true' if fuse else 'false']
run_cut(cfg,fuse);run_cut(cfg,fuse);print('profiled',cfg,fuse,flush=True)
