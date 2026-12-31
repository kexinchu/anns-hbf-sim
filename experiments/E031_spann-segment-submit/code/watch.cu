// Off-clock single-lane consumer on a second stream; record the first SQ
// descriptor seen for each epoch-tagged prefix. Bound the wait on bad input.
extern "C" __global__ void watch_prefix(const int4* tokens,const int4* final_bell,
    const int4* sq,int epoch,int grain,int count,int4* observations,unsigned long long* ticks) {
    unsigned long long start=segment_clock();
    for(int s=0;s<count;++s) {
        while(range_epoch(tokens+s)!=epoch)
            if(segment_clock()-start>2000000000ULL){ observations[s].x=-1; return; }
        int begin=s*grain, end=tokens[s].y, total=tokens[s].z;
        if(end<=begin || end>total) { observations[s].x=-2; return; }
        int4 a=sq[begin], z=sq[end-1];
        int valid=(a.w==epoch && z.w==epoch && a.y==begin && z.y==end-1 && a.z==1 && z.z==1);
        observations[s]=make_int4(valid,end,total,range_epoch(final_bell));
        ticks[s]=segment_clock();
        if(end==total) return;
    }
}
