#pragma once
#include <algorithm>
#include <cmath>
#include <mutex>

class ThermalGate {
    bool hot = false;
    double since = -1.0;
public:
    int check(int state, double now) {
        if (state < 0 || state >= 2) {
            hot = true;
            since = -1.0;
            return -1;
        }
        if (!hot) return 0;
        if (since < 0 || now < since) since = now;
        const double left = 10.0 - (now - since);
        if (left > 0) return std::max(1, int(std::ceil(left)));
        hot = false;
        since = -1.0;
        return 0;
    }
};
