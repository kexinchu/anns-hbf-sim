// Materialize the exact SPANN membership, then store original 512-D FP16 vectors
// and global IDs next to each other. Each global posting starts on a 4 KiB page.
#include "inc/Core/VectorIndex.h"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
using namespace SPTAG;
constexpr size_t N = 30000000, ShardSize = 1000000, Dim = 512, Page = 4096;
constexpr size_t VectorBytes = 2 * Dim, RecordBytes = 4 + VectorBytes;
constexpr size_t SPTAGRecordBytes = 4 + 4 * Dim, PostingPageLimit = 2048;

template <class T>
std::vector<T> read_array(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("missing " + path);
  size_t size = in.tellg();
  if (size % sizeof(T)) throw std::runtime_error("misaligned " + path);
  std::vector<T> result(size / sizeof(T));
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(result.data()), size))
    throw std::runtime_error("short read " + path);
  return result;
}
template <class T>
void write_array(const std::string& path, const std::vector<T>& data) {
  std::ofstream out(path + ".partial", std::ios::binary);
  out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
  out.close();
  if (!out || std::rename((path + ".partial").c_str(), path.c_str()))
    throw std::runtime_error("write failed " + path);
}
void merge_labels(const std::string& root) {
  auto heads = read_array<int>(root + "/heads.i32");
  std::vector<Edge> edges;
  edges.reserve(N * 3);
  for (int j = 0; j < 30; ++j) {
    auto a = read_array<Edge>(root + "/edges/edge" + std::to_string(j) + ".bin");
    edges.insert(edges.end(), a.begin(), a.end());
  }
  VectorIndex::SortSelections(&edges);
  std::vector<int> counts(heads.size()), full_counts(heads.size());
  std::vector<int> ids;
  ids.reserve(edges.size());
  const size_t cap = PostingPageLimit * Page / SPTAGRecordBytes;
  size_t pos = 0;
  for (size_t h = 0; h < heads.size(); ++h) {
    size_t first = pos, begin = ids.size();
    while (pos < edges.size() && edges[pos].node == int(h)) {
      if (pos - first < cap) {
        int id = edges[pos].tonode;
        if (id < 0 || size_t(id) >= N) throw std::runtime_error("out of range global ID");
        ids.push_back(id);
      }
      ++pos;
    }
    full_counts[h] = int(pos - first);
    counts[h] = int(ids.size() - begin);
    // The search always scans whole selected postings: ascending corpus-ID order
    // gives the identical result and page range, while allowing one output write
    // per (shard,head) when converting the 30M original vectors.
    auto lo = ids.begin() + begin;
    std::sort(lo, ids.end());
    if (std::adjacent_find(lo, ids.end()) != ids.end())
      throw std::runtime_error("repeated vector inside one head");
  }
  if (pos != edges.size()) throw std::runtime_error("invalid head assignment");
  write_array(root + "/posting_ids.i32", ids);
  write_array(root + "/counts_full.i32", full_counts);
  write_array(root + "/counts.i32", counts);
  std::cerr << "merged original=" << edges.size() << " retained=" << ids.size()
            << " max=" << *std::max_element(counts.begin(), counts.end()) << " cap=" << cap << "\n";
}
void pack(const std::string& root, const std::string& source) {
  const auto ids = read_array<int>(root + "/posting_ids.i32");
  const auto counts = read_array<int>(root + "/counts.i32");
  std::vector<size_t> pages{0}, offsets{0};
  for (int n : counts) {
    pages.push_back(pages.back() + (size_t(n) * RecordBytes + Page - 1) / Page);
    offsets.push_back(offsets.back() + n);
  }
  if (ids.size() != offsets.back()) throw std::runtime_error("incorrect directory");
  std::string outpath = root + "/posting.f16.img";
  int fd = open((outpath + ".partial").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd < 0 || posix_fallocate(fd, 0, pages.back() * Page))
    throw std::runtime_error("cannot allocate target posting file");
  auto largest = *std::max_element(counts.begin(), counts.end());
  std::vector<char> chunk(ShardSize * VectorBytes), list(size_t(largest) * RecordBytes);
  std::ifstream raw(source, std::ios::binary);
  for (int shard = 0; shard < 30; ++shard) {
    if (!raw.read(chunk.data(), chunk.size())) throw std::runtime_error("short original data");
    int first = shard * ShardSize;
    for (size_t h = 0; h < counts.size(); ++h) {
      auto head = ids.begin() + offsets[h], end = ids.begin() + offsets[h + 1];
      auto a = std::lower_bound(head, end, first), b = std::lower_bound(a, end, first + ShardSize);
      if (a == b) continue;
      char* dst = list.data();
      for (auto it = a; it != b; ++it) {
        std::memcpy(dst, &*it, 4);
        std::memcpy(dst + 4, chunk.data() + size_t(*it - first) * VectorBytes, VectorBytes);
        dst += RecordBytes;
      }
      size_t size = dst - list.data();
      auto at = pages[h] * Page + size_t(a - head) * RecordBytes;
      if (pwrite(fd, list.data(), size, at) != ssize_t(size))
        throw std::runtime_error("short posting write");
    }
    std::cerr << "wrote global posting records for shard " << shard + 1 << "/30\n";
  }
  if (fsync(fd) || close(fd) || std::rename((outpath + ".partial").c_str(), outpath.c_str()))
    throw std::runtime_error("cannot commit payload");
}
int main(int argc, char** argv) {
  if (argc != 4) return 2;
  std::string cmd = argv[1];
  if (cmd == "merge")
    merge_labels(argv[2]);
  else if (cmd == "pack")
    pack(argv[2], argv[3]);
  else
    return 2;
}
