// RTL uses the Vitis implementation; this model counts owned banks in Depth.
#include <memory>
namespace hls {
template<class T> struct block_storage { T value; };
template<class T, int Depth=2> class stream_of_blocks {
public:
    std::queue<std::shared_ptr<block_storage<T> > > blocks;
    unsigned owned = 0;
    std::mutex mutex;
    std::condition_variable changed;
};
template<class T> class write_lock {
    stream_of_blocks<T> &s;
    std::shared_ptr<block_storage<T> > p;
public:
    explicit write_lock(stream_of_blocks<T> &s_) : s(s_) {
        std::unique_lock<std::mutex> lock(s.mutex);
        wait_for(s.changed, lock, [&] { return s.owned < 2; });
        ++s.owned; p.reset(new block_storage<T>{});
    }
    ~write_lock() {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.blocks.push(p); s.changed.notify_all();
    }
    auto operator[](unsigned i) -> decltype(p->value[i]) { return p->value[i]; }
};
template<class T> class read_lock {
    stream_of_blocks<T> &s;
    std::shared_ptr<block_storage<T> > p;
public:
    explicit read_lock(stream_of_blocks<T> &s_) : s(s_) {
        std::unique_lock<std::mutex> lock(s.mutex);
        wait_for(s.changed, lock, [&] { return !s.blocks.empty(); });
        p = s.blocks.front(); s.blocks.pop();
    }
    ~read_lock() {
        std::lock_guard<std::mutex> lock(s.mutex);
        --s.owned; s.changed.notify_all();
    }
    auto operator[](unsigned i) -> decltype(p->value[i]) { return p->value[i]; }
};
}
