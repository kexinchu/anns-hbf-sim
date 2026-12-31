// Page-aligned physical packing. Whole pages are disjoint across source groups.
// Delimit groups by within-posting record offsets, filling any boundary record
// from the same corpus mmap. This avoids synchronous sub-page read/modify/write
// for millions of short postings.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <omp.h>
constexpr size_t Page = 4096, VectorBytes = 1024, RecordBytes = 1028, Million = 1000000;
std::vector<int> load_ints(const std::string& file) {
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error(file);
  size_t size = f.tellg();
  if (size % 4) throw std::runtime_error("partial label");
  std::vector<int> values(size / 4);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(values.data()), size))
    throw std::runtime_error("short label read");
  return values;
}
int main(int argc, char** argv) {
  if (argc != 9) return 2;
  const std::string root = argv[1], source = argv[2], dest = argv[3];
  const int first = std::stoi(argv[4]) * Million, last = std::stoi(argv[5]) * Million,
            step = std::stoi(argv[6]) * Million;
  int limit = std::stoi(argv[7]), threads = std::stoi(argv[8]);
  if (first < 0 || last > 30000000 || last <= first || step <= 0 || threads < 1) return 2;
  auto ids = load_ints(root + "/posting_ids.i32"), counts = load_ints(root + "/counts.i32");
  if (limit == 0) limit = counts.size();
  if (limit < 0 || limit > int(counts.size())) return 2;
  std::vector<size_t> offsets{0}, pages{0};
  for (int c : counts) {
    offsets.push_back(offsets.back() + c);
    pages.push_back(pages.back() + (size_t(c) * RecordBytes + Page - 1) / Page);
  }
  int src = open(source.c_str(), O_RDONLY),
      out = open(dest.c_str(), O_RDWR | O_CREAT | O_DIRECT, 0644);
  if (src < 0 || out < 0) throw std::runtime_error("cannot open aligned output or original corpus");
  auto size = pages[limit] * Page;
  // Retain earlier shard payload if resuming, including fully written pages.
  if (ftruncate(out, size)) throw std::runtime_error("cannot size output");
  if (fdatasync(out)) throw std::runtime_error("cannot synchronize prior buffered writes");
  posix_fadvise(out, 0, 0, POSIX_FADV_DONTNEED);
  auto raw = static_cast<const char*>(
      mmap(nullptr, 30 * Million * VectorBytes, PROT_READ, MAP_SHARED, src, 0));
  if (raw == MAP_FAILED) throw std::runtime_error("cannot map original vectors");
  const int max_count = *std::max_element(counts.begin(), counts.end());
  const size_t buf_size = ((size_t(max_count) * RecordBytes + Page - 1) / Page) * Page;
  std::vector<char> slab(size_t(std::min(step, last - first)) * VectorBytes);
  for (int low = first; low < last; low += step) {
    int high = std::min(low + step, last);
    size_t want = size_t(high - low) * VectorBytes, read = 0;
    while (read < want) {
      auto n = pread(src, slab.data() + read, std::min(want - read, size_t(256) << 20),
                     size_t(low) * VectorBytes + read);
      if (n <= 0) throw std::runtime_error("short original vector read");
      read += n;
    }
    std::atomic<int> error(0);
    unsigned long long wrote = 0;
#pragma omp parallel num_threads(threads) reduction(+ : wrote)
    {
      char* buf = nullptr;
      if (posix_memalign(reinterpret_cast<void**>(&buf), Page, buf_size)) error = ENOMEM;
#pragma omp for schedule(static)
      for (int h = 0; h < limit; ++h) {
        if (error.load()) continue;
        auto head = ids.begin() + offsets[h], end = head + counts[h];
        size_t a = std::lower_bound(head, end, low) - head;
        size_t b = std::lower_bound(head + a, end, high) - head;
        // The first new page may already contain data from an earlier shard;
        // explicitly rebuild that prefix of the page when resuming.
        size_t begin = (a * RecordBytes + (low == first ? 0 : Page - 1)) / Page * Page;
        size_t stop = (b * RecordBytes + Page - 1) / Page * Page;
        if (stop <= begin) continue;
        size_t len = stop - begin, n = counts[h];
        size_t begin_rec = begin / RecordBytes,
               end_rec = std::min(n, (stop + RecordBytes - 1) / RecordBytes);
        for (size_t i = begin_rec; i < end_rec; ++i) {
          int id = head[i];
          const char* vector = (id >= low && id < high)
                                   ? slab.data() + size_t(id - low) * VectorBytes
                                   : raw + size_t(id) * VectorBytes;
          size_t record = i * RecordBytes;
          size_t left = std::max(begin, record), right = std::min(stop, record + RecordBytes);
          if (left < record + 4) {
            auto till = std::min(right, record + 4);
            std::memcpy(buf + left - begin, reinterpret_cast<const char*>(&id) + left - record,
                        till - left);
            left = till;
          }
          if (left < right)
            std::memcpy(buf + left - begin, vector + (left - record - 4), right - left);
        }
        if (n * RecordBytes < stop) {
          size_t p = std::max(begin, n * RecordBytes);
          std::memset(buf + p - begin, 0, stop - p);
        }
        if (pwrite(out, buf, len, pages[h] * Page + begin) != ssize_t(len))
          error = errno ? errno : EIO;
        wrote += len;
      }
      free(buf);
    }
    if (error)
      throw std::runtime_error(std::string("aligned write failed: ") + std::strerror(error));
    std::cerr << "packed physical pages for global source group [" << low << "," << high
              << ") bytes=" << wrote << "\n";
  }
  if (fsync(out) || close(out)) throw std::runtime_error("cannot flush aligned pages");
}
