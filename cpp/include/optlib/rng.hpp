#pragma once
#include <cstdint>
#include <random>
#include <vector>

namespace optlib {

// Standard normals from mt19937_64 and our own inverse CDF.
class NormalRng {
 public:
  explicit NormalRng(std::uint64_t seed);
  double next();
  void fill(std::vector<double>& out);

 private:
  std::mt19937_64 gen_;
};

}  // namespace optlib
