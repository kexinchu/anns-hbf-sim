// The first submission is immutable. Form a sorted suffix of newly needed pages.
extern "C" __global__ void novel(unsigned* bits, const unsigned* seen) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<LAYOUT_WORDS) bits[i]&=~seen[i];
}
extern "C" __global__ void advance(int* sums, const int* prefix) {
    int i=threadIdx.x;
    if (i<=LAYOUT_BLOCKS) sums[i]+=*prefix;
}
extern "C" __global__ void suffix_sq(const int* pages,const int* size,const int* prefix,int4* sq,int epoch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x+*prefix;
    if(i<*size) sq[i]=make_int4(pages[i],i,1,epoch);
}
