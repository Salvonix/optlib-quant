#include "optlib/rng.hpp"

#include "optlib/math.hpp"

namespace optlib {

NormalRng::NormalRng(std::uint64_t seed) : gen_(seed) {}

double NormalRng::next() {
  // 52 random bits k in [0, 2^52): u = (k + 0.5) * 2^-52 is exact in double and lies in
  // [2^-53, 1 - 2^-53], strictly inside (0,1) (a 53-bit mapping can round to 1.0 at the tie).
  const double u = (static_cast<double>(gen_() >> 12) + 0.5) * 0x1.0p-52;
  return norm_inv(u);
}

void NormalRng::fill(std::vector<double>& out) {
  for (double& z : out) z = next();
}

}  // namespace optlib
