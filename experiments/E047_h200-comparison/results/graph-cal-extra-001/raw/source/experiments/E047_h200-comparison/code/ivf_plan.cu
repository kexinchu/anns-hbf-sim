// Logical pages in ascending order. Previously returned compressed and exact data
// can reuse the same buffer AFTER (never before) the long-code stage completes.
using Key=unsigned long long;
extern "C" __global__ void make_keys(const long long* ids, int b, int width, int phase,
        const int* pages,const int* cumulative, Key* keys,int* slots) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=b*width)return;
    bool cold=(phase<0);
    int row=i/width,j=i%width;
    int id=cold?ids[i]:ids[row*256+phase*width+j];
    int p=cold?(7500000+id/8):id/4;
    slots[i]=0;
    keys[i]=~Key(0);
    if(cold && id<6500000)return;
    // Retain earlier exact-vector pages across all feedback rounds.
    for(int r=0;r<phase;r++){
        int lo=cumulative[r],end=cumulative[r+1],hi=end;
        while(lo<hi){int mid=(lo+hi)/2; if(pages[mid]<p)lo=mid+1;else hi=mid;}
        if(lo<end && pages[lo]==p){slots[i]=lo*4+id%4;return;}
    }
    keys[i]=(Key(p)<<32)|unsigned(i);
}
extern "C" __global__ void heads(const Key* keys, int* flags,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)flags[i]=(keys[i]!=~Key(0))&&(!i||(keys[i]>>32)!=(keys[i-1]>>32));
}
extern "C" __global__ void bind_keys(const long long* ids,int width,int phase,
        const Key* keys,const int* rank,int n,int* cumulative,int* pages,int* slots) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int f=phase<0?0:phase;
    int loc=cumulative[f]+rank[i]-1;
    if(i==n-1)cumulative[f+1]=loc+1;
    if(keys[i]==~Key(0))return;
    if(!i||(keys[i]>>32)!=(keys[i-1]>>32))pages[loc]=keys[i]>>32;
    int k=int(keys[i] & 0xffffffffu);
    int id=(phase<0)?ids[k]:ids[(k/width)*256+phase*width+k%width];
    int rows=phase<0?8:4;
    slots[k]=loc*rows+id%rows;
}
extern "C" __global__ void feedback(const long long* ids,const long long* prev,int* stable,int* active,int b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=b)return;
    int unchanged=0;
    for(int j=0;j<10;j++)for(int k=0;k<10;k++)
        unchanged+=(ids[i*10+j]==prev[i*10+k]);
    int s=unchanged>=9?stable[i]+1:0;
    stable[i]=s; active[i]=s<2;
}
