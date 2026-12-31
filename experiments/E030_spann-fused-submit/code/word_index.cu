// Immutable postings grouped by 32 physical vector positions. Several lists
// may still contribute to one word, so the final union is atomic.
extern "C" __global__ void mark_indexed_words(const int4* meta, const int* source_offsets,
        const int* buckets, const int* word_offsets, const uint2* entries, unsigned* bits) {
    const int4 task = meta[blockIdx.x];
    if (!task.y) return;
    __shared__ int begin, end;
    if (threadIdx.x == 0) {
        int list = buckets[unsigned(task.w) >> 9];
        // Empty lists can share a starting offset. A live task owns the first
        // interval whose end is strictly greater than that offset.
        while (source_offsets[list+1] <= task.w) ++list;
        begin = word_offsets[list];
        end = word_offsets[list+1];
    }
    __syncthreads();
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const uint2 entry = entries[i];
        atomicOr(bits + entry.x, entry.y);
    }
}
