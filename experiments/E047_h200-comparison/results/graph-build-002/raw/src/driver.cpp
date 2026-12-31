// Runs the native BANG-Base implementation, with optional CUPTI device activity records.
#include "bang.h"
#include <cuda_runtime.h>
#include <cupti.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

static FILE* activity;
static void checked(CUptiResult rc, int line) {
    if (rc != CUPTI_SUCCESS) {
        const char* error;
        cuptiGetResultString(rc, &error);
        std::cerr << "CUPTI call at line " << line << " " << error << std::endl;
        std::abort();
    }
}
#define check(call) checked(call, __LINE__)
static void CUPTIAPI request(uint8_t** buf, size_t* size, size_t* max_records) {
    *size = 4 << 20;
    *max_records = 0;
    if (posix_memalign(reinterpret_cast<void**>(buf), 8, *size)) std::abort();
}
static void CUPTIAPI done(CUcontext ctx, uint32_t stream, uint8_t* buffer, size_t, size_t valid) {
    CUpti_Activity* rec = nullptr;
    if (valid) {
        CUptiResult result;
        while ((result = cuptiActivityGetNextRecord(buffer, valid, &rec)) == CUPTI_SUCCESS) {
            if (rec->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
                auto* m = reinterpret_cast<CUpti_ActivityMemset4*>(rec);
                uint64_t fields[]{m->start, m->end, 9, 0};
                if (fwrite(fields, sizeof(fields), 1, activity) != 1) std::abort();
            } else if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                auto* k = reinterpret_cast<CUpti_ActivityKernel9*>(rec);
                const char* names[] = {"populate_pqDist_par", "neighbor_filtering_new", "compute_neighborDist_par",
                                       "compute_parent1", "compute_BestLSets_par_sort_msort", "compute_BestLSets_par_merge",
                                       "compute_parent2", "compute_L2Dist", "compute_NearestNeighbours"};
                int op = 0;
                while (op < 9 && !strstr(k->name, names[op])) ++op;
                if (op == 9 && strstr(k->name, "unpack_page")) op = 10;
                if (op == 9) { std::cerr << "unknown kernel " << k->name << std::endl; std::abort(); }
                uint64_t fields[]{k->start, k->end, static_cast<uint64_t>(op), uint64_t(k->gridX)*k->gridY*k->gridZ};
                if (fwrite(fields, sizeof(fields), 1, activity) != 1) std::abort();
            }
        }
        if (result != CUPTI_ERROR_MAX_LIMIT_REACHED) check(result);
        size_t lost = 0;
        check(cuptiActivityGetNumDroppedRecords(ctx, stream, &lost));
        if (lost) std::abort();
    }
    free(buffer);
}
int main(int argc, char** argv) {
    if (argc != 7) { std::cerr << "prefix queries output L N profile\n"; return 2; }
    std::string out = argv[3];
    int L = atoi(argv[4]), n = atoi(argv[5]);
    int mode = atoi(argv[6]);
    bool profile = mode == 1;
    int b = atoi(getenv("BANG_BATCH")); if (b < 1) return 3;
    if (n <= 0 || n % b || L < 10 || L > 512) return 3;
    uint32_t head[2];
    std::ifstream qf(argv[2], std::ios::binary);
    qf.read((char*)head, 8);
    if (!qf || head[0] < unsigned(n) || head[1] != 512) return 4;
    std::vector<float> q(size_t(n)*head[1]), dist(n*10);
    std::vector<result_ann_t> ids(n*10), warm_ids(b*10);
    qf.read((char*)q.data(), q.size()*4);
    if (!qf) return 5;
    BANGSearch<float> ann;
    if (!ann.bang_load(argv[1])) return 6;
    ann.bang_set_searchparams(10, L, ENUM_DIST_L2);
    ann.bang_alloc(b);
    size_t avail, total;
    cudaMemGetInfo(&avail, &total);
    std::cout << "device_used_bytes " << (total-avail) << std::endl;
    for (int warm = 0; warm < 5; ++warm) {
        ann.bang_init(b);
        ann.bang_query(q.data(), b, warm_ids.data(), dist.data());
    }
    if (profile) {
        const std::string parent_file = out+".parents";
        remove(parent_file.c_str());
        setenv("BANG_PARENT_FILE", parent_file.c_str(), 1);
        activity = fopen((out+".kernels").c_str(), "wb");
        if (!activity) return 7;
        check(cuptiActivityRegisterCallbacks(request, done));
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET));
    }
    if (mode == 2) {
        setenv("BANG_CUTS", (out+".cuts").c_str(), 1);
    }
    std::ofstream times(out+".timing");
    std::ofstream spans(out+".spans", std::ios::binary);
    for (int begin = 0; begin < n; begin += b) {
        auto start = std::chrono::steady_clock::now();
        ann.bang_init(b);
        ann.bang_query(q.data()+size_t(begin)*head[1], b, ids.data()+begin*10, dist.data()+begin*10);
        if (cudaDeviceSynchronize() != cudaSuccess) return 8;
        auto end = std::chrono::steady_clock::now();
        int64_t ns[]{std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count(),
                     std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count()};
        spans.write(reinterpret_cast<const char*>(ns), sizeof(ns));
        times << std::chrono::duration<double,std::milli>(end-start).count() << '\n';
    }
    if (profile) {
        check(cuptiActivityFlushAll(0));
        check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMSET));
        fclose(activity);
    }
    std::ofstream ids_file(out+".ids", std::ios::binary);
    ids_file.write((char*)ids.data(), ids.size()*sizeof(result_ann_t));
    cudaMemGetInfo(&avail,&total); std::cout<<"device_final_bytes "<<(total-avail)<<std::endl; ann.bang_free();
    ann.bang_unload();
}
