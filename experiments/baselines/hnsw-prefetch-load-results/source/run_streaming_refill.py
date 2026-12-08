"""Matched-config continuous-refill control, without new completion scores."""
import json,time
import run_streaming as runner
from streaming_policy import StreamingExactPolicy

class RefillOnly(StreamingExactPolicy):
    def on_complete(self,wi,page,state):
        assert wi==self.wave
        # Refill already-selected candidates; do NOT inspect completed raw data.
        return self._candidates(wi)

if __name__=='__main__':
    R=runner.R
    while not (R/'streaming_frozen_selection.json').exists() or not (R/'frozen_selection.json').exists():time.sleep(2)
    frozen=json.loads((R/'streaming_frozen_selection.json').read_text());queries=runner.load('fresh',256)
    runner.StreamingExactPolicy=RefillOnly
    out={'scope':'fresh first256; stream-selected configs; initialcachedexact retained; callback refills ordinary queue but never scores arrived frontier; zero costs','results':{}}
    for layout,choices in frozen['selections'].items():
        out['results'][layout]={}
        for pool,spec in choices.items():
            value=runner.evaluate(queries,layout,spec,True);value['streaming']='refill_only'
            assert value['summary']['completion_exact_vectors']==0
            out['results'][layout][pool]=value
            print('REFILL_ONLY',layout,pool,value['summary']['time_us'],flush=True)
            runner.save('streaming_refill_fresh.json',out)
