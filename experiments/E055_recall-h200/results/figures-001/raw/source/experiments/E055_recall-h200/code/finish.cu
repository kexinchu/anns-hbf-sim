extern "C" __global__ void finish(const unsigned* original, const unsigned* ids, const float* d, unsigned* out, float* result, int off) {
  int i=threadIdx.x;
  if(i<40){int src=(i/10)*256+i%10;
    out[i]=original[ids[src+off]];result[i]=d[src];
  }
}
