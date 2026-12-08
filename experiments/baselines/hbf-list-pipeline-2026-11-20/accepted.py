import runpy
globals().update(runpy.run_path('/home/kec23008/hbf-list-pipeline-2026-11-20/experiment.py',run_name='pipeline_driver'))
configure('cache50')
ans,r=one('monolithic');print(json.dumps(r,indent=2))
