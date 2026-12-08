#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

struct Edge {uint32_t u, v; float score;};
struct Groups {
    std::vector<uint32_t> root, size;
    explicit Groups(uint32_t n): root(n), size(n,1) { std::iota(root.begin(),root.end(),0); }
    uint32_t find(uint32_t u) {
        while(root[u]!=u) { root[u]=root[root[u]];u=root[u]; }
        return u;
    }
    void join(uint32_t u,uint32_t v,uint32_t capacity) {
        u=find(u);v=find(v);
        if(u==v || size[u]+size[v]>capacity)return;
        if(size[u]<size[v])std::swap(u,v);
        root[v]=u;size[u]+=size[v];
    }
};
// Graph header u64 N,width + padded i32 adjacency. Edges packed (u32,u32,f32).
// Fallback permutation is old-ID -> new-ID. Output has exactly ceil(N/capacity) pages.
int main(int argc,char** argv) {
    if(argc!=6)throw std::runtime_error("pack graph.bin edges.bin fallback.bin output.bin capacity");
    std::ifstream graph(argv[1],std::ios::binary);
    uint64_t n,width;graph.read((char*)&n,8);graph.read((char*)&width,8);
    if(!graph || n>UINT32_MAX)throw std::runtime_error("bad graph");
    std::vector<int32_t> adj(n*width);graph.read((char*)adj.data(),adj.size()*4);
    std::ifstream ef(argv[2],std::ios::binary|std::ios::ate);
    size_t bytes=ef.tellg();ef.seekg(0);
    if(bytes%sizeof(Edge))throw std::runtime_error("bad edges");
    std::vector<Edge> edges(bytes/sizeof(Edge));ef.read((char*)edges.data(),bytes);
    std::sort(edges.begin(),edges.end(),[](auto a,auto b){
        if(a.score!=b.score)return a.score>b.score;
        if(a.u!=b.u)return a.u<b.u;return a.v<b.v;
    });
    uint32_t capacity=std::stoul(argv[5]);
    Groups groups(n);
    for(auto edge:edges)groups.join(edge.u,edge.v,capacity);
    std::vector<uint32_t> rank(n),order(n);
    std::ifstream ff(argv[3],std::ios::binary);ff.read((char*)rank.data(),n*4);
    if(!ff || !graph)throw std::runtime_error("truncated input");
    for(uint32_t u=0;u<n;u++)order[rank[u]]=u;
    // Only graph-adjacent merges for vertices not fully grouped by training.
    for(auto u:order)for(uint32_t j=0;j<width;j++){
        int32_t v=adj[u*width+j];
        if(v>=0)groups.join(u,v,capacity);
    }
    std::vector<std::vector<uint32_t>> members(n);
    for(auto u:order)members[groups.find(u)].push_back(u);
    std::vector<std::vector<uint32_t>> buckets(capacity+1);
    for(auto u:order)if(!members[u].empty()){
        buckets[members[u].size()].push_back(u);
        // Each root appears once because order is a permutation.
    }
    // Exact capacity uses splittable overflow only after best-fit complete groups.
    std::vector<uint32_t> result(n),spill;
    uint32_t page=0,used=0;
    uint64_t remaining=n;
    while(remaining) {
        uint32_t take=capacity-used;
        while(take && buckets[take].empty())--take;
        if(!take) {
            uint32_t size=capacity;
            while(size && buckets[size].empty())--size;
            if(!size)throw std::runtime_error("missing group");
            auto r=buckets[size].back();buckets[size].pop_back();
            auto &m=members[r];
            while(!m.empty()){
                result[m.back()]=page;m.pop_back();--remaining;
                if(++used==capacity){++page;used=0;}
            }
        } else {
            auto r=buckets[take].back();buckets[take].pop_back();
            for(auto u:members[r]){result[u]=page;--remaining;}
            used+=take;
            if(used==capacity){++page;used=0;}
        }
    }
    std::ofstream out(argv[4],std::ios::binary);out.write((char*)result.data(),n*4);
    std::cout << "pages " << page+(used>0) << " training_edges " << edges.size() << "\n";
}
