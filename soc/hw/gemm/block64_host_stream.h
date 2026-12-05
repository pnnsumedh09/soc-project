// Bounded, blocking host model to exercise DATAFLOW backpressure and ownership.
#include <queue>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <stdexcept>
#include <thread>
namespace hls {
inline void wait_for(std::condition_variable &cv, std::unique_lock<std::mutex> &lock,
                     const std::function<bool()> &ready) {
    if (!cv.wait_for(lock, std::chrono::seconds(10), ready))
        throw std::runtime_error("block64 host DATAFLOW timeout");
}
template<class T> class stream {
    std::queue<T> values;
    std::mutex mutex;
    std::condition_variable changed;
public:
    void write(const T &v) {
        std::unique_lock<std::mutex> lock(mutex);
        wait_for(changed, lock, [&] { return values.size() < 16; });
        values.push(v); changed.notify_all();
    }
    T read() {
        std::unique_lock<std::mutex> lock(mutex);
        wait_for(changed, lock, [&] { return !values.empty(); });
        T v = values.front(); values.pop(); changed.notify_all(); return v;
    }
};
}
