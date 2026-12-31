// Use upstream SPTAG's BKT search, RNG replica selection and edge ordering.
#include "inc/Core/VectorIndex.h"
#include "inc/Core/VectorSet.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include <omp.h>

using namespace SPTAG;
constexpr int Dim = 512, CorpusSize = 30000000, DefaultChunk = 32768;
constexpr int Replicas = 3, Candidates = 32, MaxCheck = 128;

void assign(const std::string& head_path, const std::string& corpus_path,
            const std::string& global_heads_path, const std::string& output_dir, int threads,
            int rows) {
  std::shared_ptr<VectorIndex> head;
  if (VectorIndex::LoadIndex(head_path, head) != ErrorCode::Success)
    throw std::runtime_error("cannot load head graph");
  head->SetParameter("NumberOfThreads", std::to_string(threads));
  head->SetParameter("MaxCheck", std::to_string(MaxCheck));
  head->SetParameter("HashTableExponent", "4");
  head->UpdateIndex();
  omp_set_num_threads(threads);
  const int h = head->GetNumSamples();
  std::vector<int> head_ids(h);
  std::ifstream ids(global_heads_path, std::ios::binary);
  if (!ids.read(reinterpret_cast<char*>(head_ids.data()), size_t(h) * sizeof(int)))
    throw std::runtime_error("invalid head IDs");
  std::sort(head_ids.begin(), head_ids.end());
  std::ifstream raw(corpus_path, std::ios::binary);
  if (!raw) throw std::runtime_error("missing raw corpus");
  const int chunk = DefaultChunk;
  std::vector<_Float16> input(size_t(chunk) * Dim);
  std::vector<float> data(input.size());
  const int shard_size = 1000000;
  for (int shard = 0; shard < (rows + shard_size - 1) / shard_size; ++shard) {
    const int lo = shard * shard_size, hi = std::min(rows, lo + shard_size);
    const auto outpath = output_dir + "/edge" + std::to_string(shard) + ".bin";
    if (std::ifstream(outpath, std::ios::binary).good()) continue;
    std::ofstream out(outpath + ".partial", std::ios::binary);
    if (!out || !raw.seekg(size_t(lo) * Dim * sizeof(_Float16)))
      throw std::runtime_error("failed to open shard");
    for (int start = lo; start < hi; start += chunk) {
      const int count = std::min(chunk, hi - start);
      const size_t cells = size_t(count) * Dim;
      if (!raw.read(reinterpret_cast<char*>(input.data()), cells * sizeof(_Float16)))
        throw std::runtime_error("short raw read");
#pragma omp parallel for
      for (size_t i = 0; i < cells; ++i) data[i] = float(input[i]);
      auto bytes = ByteArray(reinterpret_cast<uint8_t*>(data.data()), cells * sizeof(float), false);
      std::shared_ptr<VectorSet> set =
          std::make_shared<BasicVectorSet>(bytes, VectorValueType::Float, Dim, count);
      std::unordered_set<int> excluded;
      auto end = std::lower_bound(head_ids.begin(), head_ids.end(), start + count);
      for (auto h = std::lower_bound(head_ids.begin(), end, start); h != end; ++h)
        excluded.insert(*h - start);
      std::vector<Edge> edges(size_t(count) * Replicas);
      head->ApproximateRNG(set, excluded, Candidates, edges.data(), Replicas, threads, 0, 0, 1.0f,
                           0);
      size_t valid = 0;
      for (int i = 0; i < count; ++i) {
        for (int j = 0; j < Replicas; ++j) {
          Edge e = edges[size_t(i) * Replicas + j];
          if (e.node == MaxSize) break;
          e.tonode = start + i;
          edges[valid++] = e;
        }
      }
      if (!out.write(reinterpret_cast<char*>(edges.data()), valid * sizeof(Edge)))
        throw std::runtime_error("short edge write");
    }
    out.close();
    if (!out || std::rename((outpath + ".partial").c_str(), outpath.c_str()))
      throw std::runtime_error("failed to close shard");
    std::cerr << "completed raw corpus shard " << shard + 1 << "/30\n";
  }
}

int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) return 2;
  static_assert(sizeof(Edge) == 12);
  const int rows = argc == 7 ? std::stoi(argv[6]) : int(CorpusSize);
  if (rows <= 0 || size_t(rows) > CorpusSize) return 2;
  assign(argv[1], argv[2], argv[3], argv[4], std::stoi(argv[5]), rows);
}
