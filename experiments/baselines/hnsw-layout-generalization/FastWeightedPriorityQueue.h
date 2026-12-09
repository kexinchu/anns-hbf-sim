#pragma once
#include <vector>
#include <cstdint>
#include <algorithm>

template<typename Key> class FastWeightedPriorityQueue {
    std::vector<Key> heap;
    std::vector<int> position;
    std::vector<float> priority;
    std::vector<int64_t> stamp;
    int64_t counter = 0;
    bool better(Key a, Key b) const {
        return priority[a] > priority[b] || (priority[a] == priority[b] && stamp[a] > stamp[b]);
    }
    void swap_at(int a, int b) {
        std::swap(heap[a],heap[b]); position[heap[a]]=a; position[heap[b]]=b;
    }
    void up(int i) {
        while(i>0) { int p=(i-1)/2; if(!better(heap[i],heap[p])) break; swap_at(i,p); i=p; }
    }
    void down(int i) {
        while(2*i+1<int(heap.size())) {
            int c=2*i+1;
            if(c+1<int(heap.size()) && better(heap[c+1],heap[c])) ++c;
            if(!better(heap[c],heap[i])) break;
            swap_at(i,c); i=c;
        }
    }
    void change(Key key, float amount) {
        int i=position[key]; if(i<0) return;
        priority[key]+=amount; stamp[key]=++counter;
        if(i>0 && better(key,heap[(i-1)/2])) up(i); else down(i);
    }
public:
    explicit FastWeightedPriorityQueue(int n):heap(n),position(n),priority(n,0),stamp(n) {
        for(int i=0;i<n;++i) {heap[i]=i;position[i]=i;stamp[i]=-i;}
    }
    void increment(Key key,float amount) {change(key,amount);}
    void decrement(Key key,float amount) {change(key,-amount);}
    Key pop() {
        Key key=heap[0];position[key]=-1;
        if(heap.size()==1) {heap.pop_back();return key;}
        heap[0]=heap.back();heap.pop_back();position[heap[0]]=0;down(0);return key;
    }
};
