from pathlib import Path
p=Path(__file__).resolve().parent/'finalize_evidence_directory.py';s=p.read_text();s=s.replace("'confirmation527_latency.pdf',","'confirmation527_latency.pdf','factor_width.png','factor_width.pdf',");p.write_text(s)
import runpy
runpy.run_path(str(p),run_name='__main__')
