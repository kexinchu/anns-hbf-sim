"""Run a bounded CUPTI price cross-check in parallel with the detailed SG3 validations."""
from record import *
from concurrent.futures import ThreadPoolExecutor
out=Path(sys.argv[1])
def job(args):
    subprocess.run([sys.executable,'-B',E/'code'/args[0],out,'build-001',*args[1:]],check=True)
with ThreadPoolExecutor(2) as pool:
    list(pool.map(job,[
      ['grid.py','2','lists-nsys-base-001:sq-lists-002:rummy_b16','lists-nsys-base-001:sq-lists-002:spann_b64','lists-nsys-edge-001:sq-mixed-001:spann_b[78][024]'],
      ['check47.py','sweep-spann-001:spann_b4_w1','sweep-rummy-001:rummy_b16_w2:400','sweep-mixed-001:bang_b448_w1','sweep-mixed-001:ivf_b64_w1','sweep-mixed-001:fusion_b64_w1']]))
