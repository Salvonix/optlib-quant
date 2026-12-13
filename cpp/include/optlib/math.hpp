#pragma once

namespace optlib {

double norm_pdf(double x);
double norm_cdf(double x);
// Inverse of norm_cdf for p in (0,1); +-inf at 0/1, NaN outside.
double norm_inv(double p);

}  // namespace optlib
