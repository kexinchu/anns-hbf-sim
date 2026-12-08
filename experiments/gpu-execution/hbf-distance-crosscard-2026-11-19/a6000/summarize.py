import json,csv,statistics,pathlib
a=json.load(open('result.json')); k=json.load(open('kexin-result.json'))
assert a['source_sha256']==k['source_sha256'] and a['kernel_sha256']==k['kernel_sha256']
assert a['input_sha256']==k['input_sha256']
out={'all_source_kernel_input_hashes_equal':True,'timings':{},'profile':[]}
for tag,r in [('a6000',a),('4060',k)]:
    out['timings'][tag]={n:statistics.mean(x['mean_ms'] for x in r['rows'] if x['format']==n) for n in ['fp32','bf16','fp8']}
for p in ['profile-raw.csv','profile-lut-raw.csv']:
    rows=list(csv.DictReader(open(p)))
    for row in rows:
        if not row['ID'].isdigit():continue
        selected={key:({'value':val,'unit':rows[0][key]} if key!='Kernel Name' else val) for key,val in row.items() if key in ['Kernel Name','gpu__time_duration.sum','smsp__inst_executed.sum','dram__bytes.sum.per_second','sm__throughput.avg.pct_of_peak_sustained_elapsed','l1tex__throughput.avg.pct_of_peak_sustained_active','smsp__thread_inst_executed_per_inst_executed.ratio']}
        out['profile'].append(selected)
ab=json.load(open('ablation.json'))
out['ablation']={n:statistics.mean(x['ms'] for x in ab['rows'] if x['name']==n) for n in ['fp8','lut']}
pathlib.Path('summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
