from pathlib import Path
import json,hashlib,shutil,datetime,runpy
R=Path(__file__).resolve().parent.parent;A=R/'residual_analysis';ST=R/'residual_evidence_stage'
p=A/'FINAL_ANALYSIS.md';s=p.read_text();note='这些95%区间仅反映固定成本模型下的query抽样不确定性，不包含GPU计时估计误差或HBF硬件模型不确定性。'
if note not in s:s=s.replace('兑现比例=(普通−候选)/(普通−oracle)。','兑现比例=(普通−候选)/(普通−oracle)。'+note);p.write_text(s)
runpy.run_path(str(A/'stage_evidence.py'),run_name='__main__')
for name in ['FINAL_ANALYSIS.md','HARDWARE_ATTRIBUTION.md','LEGAL_RETRY_ATTRIBUTION.md','PAGE_RELEASE_ATTRIBUTION.md','CONFIRMATION_INDEPENDENT_AUDIT.md','confirmation527_latency.png','confirmation527_latency.pdf','factor_width.png','factor_width.pdf','confirmation527_summary.json']:
 src=A/name
 if src.exists():shutil.copy2(src,ST/name)
for name in ['FACTOR_ATTRIBUTION.md','CONDITIONAL_ORACLE_DESIGN_AUDIT.md','FINAL_INDEPENDENT_CAUSAL_AUDIT.md','REALIZABLE_CANDIDATE_REVIEW.md','candidate_final_frozen.json']:
 for src in [A/name,R/name]:
  if src.exists():shutil.copy2(src,ST/name);break
# Source producer and evidence manifest remain separate; no compression required.
(ST/'README_STAGE.md').write_text('Complete uncompressed evidence directory for the remote HNSW prefetch residual study. Start with FINAL_ANALYSIS.md and CONFIRMATION_INDEPENDENT_AUDIT.md. validation/ contains tuning evidence; factors/ contains exploratory existing-fresh diagnostics; confirmation/ contains the reserved527 assets and completed per-query results. GPU timings are hardware component measurements; HBF latency is modeled event replay. No old local experiment results are included. External SIFT base/index/layout data are not duplicated. Verify relative file hashes with SHA256SUMS.\n')
m=json.loads((ST/'STAGE_MANIFEST.json').read_text());m['status']='EVIDENCE_DIRECTORY_COMPLETE';m['root_report_pending']=False;m['finalized_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();m['files']=[{'path':str(p.relative_to(ST)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(ST.rglob('*')) if p.is_file() and p.name not in ['STAGE_MANIFEST.json','SHA256SUMS']];m['total_bytes']=sum(v['bytes'] for v in m['files']);(ST/'STAGE_MANIFEST.json').write_text(json.dumps(m,indent=2))
lines=[hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(ST)) for p in sorted(ST.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'];(ST/'SHA256SUMS').write_text('\n'.join(lines)+'\n')
print('FINAL',len(lines),m['total_bytes'],ST)
