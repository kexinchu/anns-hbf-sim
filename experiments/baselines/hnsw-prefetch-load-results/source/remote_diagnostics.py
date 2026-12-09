"""Frozen-policy factor controls, executed only on an allowed remote host."""
import socket
HOST=socket.gethostname().lower()
if not (HOST.startswith('cloudsys') or HOST.split('.')[0]=='kexin-server'):raise SystemExit('remote only')
import argparse,json,copy
from remote_experiment import *
import remote_experiment as E
COUNTS=[]
class CountedPolicy(E.CausalPolicy):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.counts={'early_exact_call_waves':0,'early_exact_extrapolated_waves_gt24':0,'early_exact_unobserved_count23_waves':0};COUNTS.append(self.counts)
    def prepare(self,*a,**kw):
        before=self.ready_frontier_skips
        result=super().prepare(*a,**kw);n=self.exact_scored_this_wave
        self.counts['early_exact_call_waves']+=int(n>0)
        self.counts['early_exact_extrapolated_waves_gt24']+=int(n>24)
        self.counts['early_exact_unobserved_count23_waves']+=int(n==23)
        # Ex-post diagnostic only, after every policy decision is complete.
        wi=a[0]
        if self.scores is not None and self.s.get('mode')=='standalone' and self.ready_frontier_skips==before and self.q['frontier_nodes'][wi] and wi+1<len(self.q['parents']):
            qs,fs=self.scores[wi];ranked=[(float(v),1,i) for i,v in enumerate(fs)]
            if len(qs):ranked.append((float(qs[0]),0,0))
            ranked.sort();ids=[self.q['frontier_nodes' if typ else 'queue'][wi][i] for value,typ,i in ranked]
            actual=self.q['parents'][wi+1]
            for key,value in [('nonready_parent_predictions',1),('nonready_parent_top1_correct',int(actual in ids[:1])),('nonready_parent_top2_correct',int(actual in ids[:2]))]:self.counts[key]=self.counts.get(key,0)+value
        return result
E.CausalPolicy=CountedPolicy
import multiprocessing as mp
from functools import lru_cache
DATA=None;PROFILE=None
@lru_cache(None)
def flat_scores(method):return load_scores('fresh',method)
def task(job):
    layout,pool,fam,spec,control=job
    flat=flat_scores(spec['method']) if fam in ('pq','pca') else None
    p=copy.deepcopy(PROFILE);s=dict(spec)
    if control=='free_approx':
        model=p['models'][s['method']]
        for k in list(model):
            if k in ('prep_us','cold_prep_us','score_select_us_perwave','cold_score_select_us_perwave'):model[k]=0.
            elif k.endswith('_by_k') and isinstance(model[k],dict):model[k]={j:0. for j in model[k]}
    elif control=='io_only':s['timing_kind']='ideal';s['full_distance_cost']=False
    elif control=='upfront':s['prep_mode']='upfront'
    COUNTS.clear();rec=evaluate(DATA,'fresh',layout,s,p,flat);rec['control']=control
    for row,count in zip(rec['rows'],COUNTS):row.update(count)
    rec['summary']=summarize(rec['rows'])
    rec['early_exact_count_scope']='same frozen policy on first256 fresh; count>24 extrapolated, count23 unobserved interpolation; all early exact costs fitted'
    return layout,pool,fam,control,rec
if __name__=='__main__':
    import fcntl,sys
    lock=(R/'remote_diagnostics.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
    if (R/'remote_diagnostics_complete.json').exists():
        print('REMOTE_DIAGNOSTICS_ALREADY_COMPLETE',flush=True);sys.exit(0)
    a=argparse.ArgumentParser();a.add_argument('--profile',required=True);args=a.parse_args()
    PROFILE=json.loads((R/args.profile).read_text());frozen=json.loads((R/'remote_frozen_selection.json').read_text())
    DATA=load('fresh',256);out={};jobs=[]
    for layout,pools in frozen['selections'].items():
        for pool,families in pools.items():
            strong=min(('ordinary','cached_exact'),key=lambda f:families[f]['validation_us'])
            for fam in (strong,'pq','pca'):
                entry=families[fam];spec={k:v for k,v in entry.items() if k not in ('ledger','cache_plan','validation_us')}
                for control in (['main','free_approx','io_only','upfront'] if fam in ('pq','pca') else ['main','io_only']):jobs.append((layout,pool,fam,spec,control))
    with mp.get_context('fork').Pool(4) as pool:
        for layout,budget,fam,control,rec in pool.imap_unordered(task,jobs):
            out.setdefault(layout,{}).setdefault(budget,{})[fam+'_'+control]=rec
            print(layout,budget,fam,control,rec['summary']['time_us'],flush=True)
            target=R/'remote_factor_controls.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(out));tmp.replace(target)

    (R/'remote_diagnostics_complete.json').write_text(json.dumps({'host':HOST,'completed':True,'queries':256,'workers':4}))
