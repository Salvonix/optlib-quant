#pragma once
#include <limits>

namespace optlib {

enum class OptionType { Call, Put };
enum class ExerciseStyle { European, American };

struct OptionSpec {
  OptionType type;
  ExerciseStyle style;
  double K;
  double T;
};

struct MarketData {
  double S;
  double r;
  double q;
  double sigma;
};

struct Greeks {
  double delta = std::numeric_limits<double>::quiet_NaN();
  double gamma = std::numeric_limits<double>::quiet_NaN();
  double vega = std::numeric_limits<double>::quiet_NaN();
  double theta = std::numeric_limits<double>::quiet_NaN();
  double rho = std::numeric_limits<double>::quiet_NaN();
};

struct PricingResult {
  double price;
  double std_error = 0.0;
  Greeks greeks;
};

// Throws std::invalid_argument if K, T, S or sigma <= 0 (or NaN).
void validate(const OptionSpec& spec, const MarketData& mkt);

}  // namespace optlib
