"""Check full event streams against stored small cases with all index modes."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
from run import HERE, sha

SAMPLE={'contrast':['bank8-0','bank8-1'],
        'small':['one-cold','one-warm','strict-pair','planes-pair','split-3-64','burst-3-64'],
        'service':['c4_t15_burst','c1_t15_isolated']}


def main(exes):
    assert len(exes)==3
    cases=[]
    for group,names in SAMPLE.items():
        raw=HERE/'results'/(group+'-001')/'raw'
        for item in map(json.loads,(raw/'cases.jsonl').read_text().splitlines()):
            name=item['name']
            if name not in names:
                continue
            expected=gzip.decompress((raw/(name+'.jsonl.gz')).read_bytes())
            trace=gzip.decompress((raw/(name+'.tsv.gz')).read_bytes())
            assert item['output_sha256']==sha(expected) and item['input_sha256']==sha(trace)
            for binary in exes:
                out=subprocess.check_output([binary,*item['argv']],input=trace,timeout=20)
                assert out==expected
            cases.append(dict(suite=group,name=name,sha256=sha(expected),modes=['ON','CHECK','OFF']))
    assert len(cases)==sum(map(len,SAMPLE.values()))
    print(json.dumps(cases,indent=2))


if __name__=='__main__':
    main([Path(p).resolve() for p in sys.argv[1:]])
