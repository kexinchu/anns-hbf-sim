"""Post-freeze validation-only stronger baseline audit; never loads fresh."""
import remote_run_experiments as d
from remote_run_experiments import *
if __name__=='__main__':
    d.PROFILE=json.loads((R/'gpu_cost_profile_optimized_frozen.json').read_text());d.DATA=load('validation');d.SPLIT='validation';d.ROWROOT=R/'remote_rows'
    screen=json.loads((R/'remote_validation_screen.json').read_text());out={};jobs=[]
    for layout in ('gorder','porder'):
        for pool in (8,16,32):
            for best in rank(screen[layout],pool,'cached_exact')[:2]:jobs.append((layout,dict(best['spec'],skip_ready_frontier=True,ready_queue_k=8),256))
    batch(jobs,out,'remote_postfreeze_cached_gate_validation',4)
    summary={'host':HOST,'scope':'post-freeze validation only; no fresh reads, no changes to primary frozen selection','best':{}}
    for layout in out:
        summary['best'][layout]={str(pool):rank(out[layout],pool,'cached_exact')[0] for pool in (8,16,32)}
    save(R/'remote_postfreeze_cached_gate_best.json',summary)
