#pragma once
#include "gpu_ftl.hpp"
#include <atomic>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace sg3 {
// ABI shared with the CUDA producer. Only the simulated controller runs
// here. Consumer/producer counters are monotonically increasing, modulo
// indexing applies to the CQ storage alone. No host-side slot allocation.
class Mailbox {
    using W=gpu_ftl::u32;
    static constexpr W G=gpu_ftl::slot_pages, Q=gpu_ftl::credit_limit;
    static constexpr W B=gpu_ftl::bell_pages, bell_count=G/B;
    static constexpr W sq=1024, door=sq+8*G, cq=door+4*bell_count, words=cq+4*Q;
    W* data=nullptr;
    const std::byte* media=nullptr;
    std::size_t media_bytes=0;
    static constexpr std::size_t payload_bytes=std::size_t(Q)*4096;
    std::size_t mapping_bytes=words*sizeof(W);
    static_assert(std::atomic_ref<W>::is_always_lock_free);
    W load(W i) const {return std::atomic_ref<W>(data[i]).load(std::memory_order_acquire);}
    void store(W i,W value) {std::atomic_ref<W>(data[i]).store(value,std::memory_order_release);}
    void wait(W offset,W target) const {
        if(load(2))throw std::runtime_error("CUDA mailbox error");
        if(load(offset)>=target)return;
        auto until=std::chrono::steady_clock::now()+std::chrono::seconds(120);
        do {
            if(load(2))throw std::runtime_error("CUDA mailbox rejected completion");
            if(std::chrono::steady_clock::now()>until)
                throw std::runtime_error("CUDA mailbox timeout at "+std::to_string(offset)+" waiting for "+std::to_string(target));
            std::this_thread::yield();
        } while(load(offset)<target);
    }
public:
    explicit Mailbox(const std::filesystem::path& path,const std::filesystem::path& image={}) {
        if(!image.empty()) {
            mapping_bytes+=payload_bytes;
            media_bytes=std::filesystem::file_size(image);
            if(!media_bytes || media_bytes%4096)throw std::runtime_error("invalid media size");
        }
        if(std::filesystem::file_size(path)!=mapping_bytes)throw std::runtime_error("bad CUDA mailbox size");
        int fd=::open(path.c_str(),O_RDWR);
        if(fd<0)throw std::runtime_error("cannot open CUDA mailbox");
        auto p=mmap(nullptr,mapping_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        ::close(fd);
        if(p==MAP_FAILED)throw std::runtime_error("mmap failed");
        data=static_cast<W*>(p);
        if(media_bytes) {
            int file=::open(image.c_str(),O_RDONLY);
            auto bytes=file<0 ? MAP_FAILED : mmap(nullptr,media_bytes,PROT_READ,MAP_PRIVATE,file,0);
            if(file>=0)::close(file);
            if(bytes==MAP_FAILED){
                munmap(data,mapping_bytes);
                throw std::runtime_error("cannot map immutable media");
            }
            media=static_cast<const std::byte*>(bytes);
        }
    }
    Mailbox(const Mailbox&)=delete;
    Mailbox& operator=(const Mailbox&)=delete;
    ~Mailbox(){
        if(media)munmap(const_cast<std::byte*>(media),media_bytes);
        if(data)munmap(data,mapping_bytes);
    }
    gpu_ftl::PageCommand read(W epoch,W offset,W n,W ordinal) {
        if(ordinal>=Q)wait(1,ordinal-Q+1); // ACKs consumed by the GPU
        W slot=(epoch-1)%2;
        if(offset%B==0){
            if(media && !offset) {
                wait(32+epoch,n);
                if(load(32+epoch)!=n)throw std::runtime_error("device count disagrees with workload");
            }
            W idx=door+2*(slot*bell_count+offset/B);
            wait(idx+1,epoch);
            if(load(idx+1)!=epoch || load(idx)!=std::min(n,offset+B))
                throw std::runtime_error("stale or incomplete SQ doorbell");
        }
        auto p=data+sq+4*(slot*G+offset);
        return {p[0],p[1],p[2],p[3]};
    }
    void ack(W count,const gpu_ftl::Completion& c,W page) {
        if(count>=Q)wait(1,count-Q+1);
        if(media) {
            if(page>=media_bytes/4096)throw std::runtime_error("read outside immutable media");
            // The virtual device returns a full logical page, in CQ order.
            std::memcpy(data+words+1024*(count%Q),media+std::size_t(page)*4096,4096);
        }
        auto p=data+cq+4*(count%Q);
        p[0]=c.ordinal;p[1]=c.destination;p[2]=c.epoch;p[3]=c.status;
        store(0,count+1);
    }
    void ready(W epoch) const {wait(4+(epoch-1)%2,epoch);}
    void scored(W epoch) {store(6+(epoch-1)%2,epoch);}
    void drain(W n) const {wait(1,n);wait(8,32);}
};
} // namespace sg3
