#include "../../src/ThermalGate.hpp"
#include <cassert>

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
}
