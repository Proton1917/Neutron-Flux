#include "../crates/flux-cuda/kernels/graph_cache.h"
#include <cassert>

struct Replay {
    static inline int alive = 0;
    int runs = 0;
    Replay() { ++alive; }
    Replay(const Replay &) = delete;
    ~Replay() { --alive; }
};

int main() {
    {
        flux::GraphCache<Replay> cache;
        cache.acquire(1, 2)->runs = 10;
        cache.acquire(2, 2)->runs = 20;
        for (unsigned i = 3; i < 300; ++i)
            assert(!cache.acquire(i, 2));
        assert(cache.acquire(1, 2)->runs == 10);
        assert(!cache.acquire(3, 2));
        assert(cache.acquire(3, 2)->runs == 0);
        assert(Replay::alive == 2);
        assert(cache.acquire(1, 2)->runs == 10);
        assert(!cache.acquire(2, 2)); // coldest key was evicted
        assert(cache.acquire(4, 3));  // larger budget for another mode
        assert(Replay::alive == 3);
        assert(!cache.acquire(5, 2));
        assert(cache.acquire(5, 2));
        assert(Replay::alive == 3);
    }
    assert(Replay::alive == 0);
    {
        flux::GraphCache<Replay> cache;
        assert(!cache.acquire(0, 0));
        assert(cache.acquire(0, 2));
        assert(cache.acquire(1, 2));
        assert(!cache.acquire(2, 2));
        assert(!cache.acquire(3, 2));
        cache.acquire(2, 2)->runs++;
        cache.acquire(3, 2)->runs++;
        assert(cache.acquire(2, 2)->runs == 1);
        assert(cache.acquire(3, 2)->runs == 1);
    }
    assert(Replay::alive == 0);
}
