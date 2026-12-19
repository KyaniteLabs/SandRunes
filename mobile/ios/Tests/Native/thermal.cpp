#include "../../src/ThermalGate.hpp"
#include <cassert>
#include <cstdlib>
#include <thread>
#include <vector>

int main() {
    ThermalGate gate;
    assert(gate.check(0, 0) == 0);
    assert(gate.check(1, 1) == 0);
    assert(gate.check(2, 2) < 0);
    assert(gate.check(1, 5) == 10);
    assert(gate.check(0, 14.9) == 1);
    assert(gate.check(3, 14.99) < 0);
    assert(gate.check(0, 15) == 10);
    assert(gate.check(1, 25) == 0);
    assert(gate.check(-1, 26) < 0);

    // Concurrent stress check (verified under ThreadSanitizer where available).
    ThermalGate shared;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&shared, t]() {
            for (int i = 0; i < 2000; ++i) {
                const int state = (i + t) % 4;
                const double now = 100.0 + static_cast<double>(i) * 0.05;
                const int rc = shared.check(state, now);
                if (state < 0 || state >= 2) {
                    if (!(rc < 0)) {
                        std::abort();
                    }
                } else {
                    if (!(rc >= 0)) {
                        std::abort();
                    }
                }
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }
}
