// Inspect the entire directed ACE graph and add only edges needed for
// reachability from the fixed BANG entry. Preserve the original BFS tree.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

struct Change { uint32_t source, slot, target; };
constexpr uint32_t unseen = UINT32_MAX;
int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const uint32_t n = std::stoul(argv[2]), entry = std::stoul(argv[3]);
    const size_t values = size_t(n)*64*sizeof(uint32_t);
    int fd = open(argv[1],O_RDONLY);
    struct stat s;
    if (fd < 0 || fstat(fd,&s) || s.st_size < ssize_t(values) || entry >= n) return 3;
    const size_t header = s.st_size-values;
    if (header > 16384 || header % 4) return 4;
    auto* ptr = static_cast<char*>(mmap(nullptr,s.st_size,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,0));
    if (ptr == MAP_FAILED) return 5;
    close(fd);
    auto* graph = reinterpret_cast<uint32_t*>(ptr+header);
    std::vector<uint32_t> parent(n,unseen), frontier, next;
    uint32_t reached = 0;
    auto traverse = [&](uint32_t root,uint32_t predecessor) {
        parent[root]=predecessor;
        frontier={root};
        ++reached;
        while (!frontier.empty()) {
            std::sort(frontier.begin(),frontier.end());
            next.clear();
            for (uint32_t u:frontier) {
                const auto* row = graph + size_t(u)*64;
                for (int i=0;i<64;++i) {
                    uint32_t v=row[i];
                    if (v>=n) { std::cerr<<"invalid neighbor "<<v<<" at "<<u<<std::endl; std::exit(6); }
                    if (parent[v] == unseen) { parent[v]=u; next.push_back(v); ++reached; }
                }
            }
            frontier.swap(next);
        }
    };
    traverse(entry,entry);
    uint32_t initial=reached;
    std::vector<Change> changes;
    for (uint32_t u=0;u<n;++u) {
        if (parent[u]!=unseen) continue;
        auto* row=graph+size_t(u)*64;
        bool linked=false;
        // A reverse edge from a nearby already reachable node usually suffices.
        // If the whole component is disconnected use a deterministic reachable node.
        for(uint64_t attempt=0;attempt<64ULL+n && !linked;++attempt) {
            uint32_t from=attempt<64 ? row[attempt] : (uint64_t(u)+attempt-64)%n;
            if(parent[from]==unseen) continue;
            auto* link=graph+size_t(from)*64;
            for(int i=63;i>=0;--i) {
                if(parent[link[i]]==from) continue;
                changes.push_back({from,uint32_t(i),u});
                link[i]=u;
                traverse(u,from);
                linked=true;
                break;
            }
        }
        if(!linked) return 7;
    }
    if(reached!=n) return 8;
    std::cout<<"before "<<initial<<" after "<<reached<<" added "<<changes.size()<<std::endl;
    // Validate the final graph independently, including the modified rows.
    std::fill(parent.begin(),parent.end(),unseen);
    reached=0;
    traverse(entry,entry);
    if(reached!=n) return 9;
    std::ofstream out(argv[4],std::ios::binary);
    out.write(reinterpret_cast<const char*>(changes.data()),changes.size()*sizeof(Change));
    std::cout<<"verified "<<reached<<" from entry "<<entry<<std::endl;
    return out.good()?0:10;
}
