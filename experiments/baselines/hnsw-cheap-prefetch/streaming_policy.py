"""Completion-driven exact lookahead; optimistic zero-score-cost diagnostic."""
from collections import defaultdict
import numpy as np
from experiment import UPPER

class StreamingExactPolicy:
    def __init__(self,query,pages,pins,queue_k=8,new_k=1):
        self.q=query;self.pages=pages;self.pins=pins;self.queue_k=queue_k;self.new_k=new_k
        self.wave=-1;self.known=[];self.front=[];self.page_indices=[];self.scored=set();self.values={}
        self.exact_vectors=0;self.start_exact_vectors=0;self.completion_exact_vectors=0;self.graph_metadata_bytes=0
        self.exact_done_by_wave=[0]*len(query['frontier_nodes'])
        for field,target in [('predictions',self.known),('frontier_predictions',self.front)]:
            for groups in query[field]:target.append([list(dict.fromkeys(int(pages[v]) for v in g if not pins[pages[v]])) for g in groups])
        for nodes in query['frontier_nodes']:
            lookup=defaultdict(list)
            for i,v in enumerate(nodes):lookup[int(pages[v])].append(i)
            self.page_indices.append(lookup)
    def _score(self,wi,i):
        if i in self.scored:return False
        # Caller has already established current raw residency or just completed
        # this current-frontier node's page transfer. No future wave is read.
        self.values[i]=float(self.q['_gated_exact'][wi][i]);self.scored.add(i);self.exact_vectors+=1;self.exact_done_by_wave[wi]+=1
        return True
    def _candidates(self,wi):
        queue=self.q['queue'][wi]
        threshold=self.q['queue_scores'][wi][0] if queue else float('inf')
        chosen=[i for i in sorted(self.values,key=lambda i:(self.values[i],i))[:self.new_k] if self.values[i]<threshold]
        groups=[self.front[wi][i] for i in chosen]+self.known[wi][:self.queue_k]
        self.graph_metadata_bytes+=128*len(groups)
        return list(dict.fromkeys(p for group in groups for p in group))
    def prepare(self,wi,pages,groups,state):
        self.wave=wi;self.scored=set();self.values={}
        for i,v in enumerate(self.q['frontier_nodes'][wi]):
            page=int(self.pages[v])
            if UPPER[v] or self.pins[page] or page in state['host']:
                self.start_exact_vectors+=self._score(wi,i)
        return self._candidates(wi),0.
    def on_complete(self,wi,page,state):
        assert wi==self.wave
        for i in self.page_indices[wi].get(int(page),[]):
            self.completion_exact_vectors+=self._score(wi,i)
        return self._candidates(wi)
