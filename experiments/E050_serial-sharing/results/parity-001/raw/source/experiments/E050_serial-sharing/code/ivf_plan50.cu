// E050. Use the same code for both software ownership policies.
// Initial 24 bits are physical pages. The planner drops the owner tag before SQ.
using U=unsigned long long;
constexpr int POS=20; // 1024 queries x 512 rows
constexpr U PMASK=(1ull<<24)-1;
extern "C" __global__ void make_keys(const long long* ids, int batch, int width, int phase,
        int private_mode, const U* directory,const int* cumulative, U* keys,int* slots) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=batch*width)return;
    bool cold=(phase<0);
    int row=i/width,j=i%width;
    int id=cold?ids[i]:ids[row*256+phase*width+j];
    slots[i]=-1;
    keys[i]=~U(0);
    // Four cold traces only retain physical page IDs in the archive.
    // They use -(page + 2) for addresses and -1 for padding in audit mode.
    if(cold && id>=-1 && id<6500000)return;
    int p=cold?(id<0?-id-2:7500000+id/8):id/4;
    U tag=(U(private_mode*row)<<24)|unsigned(p);
    // Lookup earlier exact-vector segments of this batch. None span the
    // cold-to-exact boundary. Rows with private tags can only hit their own page.
    for(int r=0;r<phase;r++) {
        int lo=cumulative[r],end=cumulative[r+1],hi=end;
        while(lo<hi){int mid=(lo+hi)/2; if(directory[mid]<tag)lo=mid+1;else hi=mid;}
        if(lo<end && directory[lo]==tag){slots[i]=lo*4+id%4;return;}
    }
    keys[i]=(tag<<POS)|unsigned(i);
}
extern "C" __global__ void heads(const U* keys, int* flags,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)flags[i]=(keys[i]!=~U(0))&&(!i||(keys[i]>>POS)!=(keys[i-1]>>POS));
}
extern "C" __global__ void bind_keys(const long long* ids,int width,int phase,
        const U* keys,const int* rank,int n,int* cumulative,U* directory,int* pages,int* slots) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int f=phase<0?0:phase;
    int loc=cumulative[f]+rank[i]-1;
    if(i==n-1)cumulative[f+1]=loc+1;
    if(keys[i]==~U(0))return;
    U tag=keys[i]>>POS;
    if(!i||tag!=(keys[i-1]>>POS)){directory[loc]=tag;pages[loc]=int(tag&PMASK);}
    int k=int(keys[i]&((1u<<POS)-1));
    int id=(phase<0)?ids[k]:ids[(k/width)*256+phase*width+k%width];
    int rows=phase<0?8:4;
    slots[k]=id<0? -(loc+2) : loc*rows+id%rows;
}
