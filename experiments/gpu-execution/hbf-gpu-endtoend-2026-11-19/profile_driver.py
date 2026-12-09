exec(open('run.py').read().split('# Warm compilation')[0])
method=os.environ.get('PROFILE_METHOD','fused32');B=2048
run(q[:B],method);cp.cuda.runtime.deviceSynchronize();run(q[:B],method);print('profile complete',flush=True)
