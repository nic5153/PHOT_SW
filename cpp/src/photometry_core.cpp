#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#if defined(_WIN32)
#define NEON_EXPORT __declspec(dllexport)
#else
#define NEON_EXPORT
#endif

namespace {

template <typename T>
double median(std::vector<T>& values) {
  if (values.empty()) {
    return 0.0;
  }
  const std::size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  const double upper = static_cast<double>(values[middle]);
  if (values.size() % 2 != 0) {
    return upper;
  }
  const auto lower = std::max_element(values.begin(), values.begin() + middle);
  return (static_cast<double>(*lower) + upper) / 2.0;
}

std::size_t clipped_start(double center, double radius) {
  return center > radius ? static_cast<std::size_t>(std::floor(center - radius))
                         : 0;
}

std::size_t clipped_end(double center, double radius, std::size_t limit) {
  return std::min(
      limit,
      static_cast<std::size_t>(
          std::max(0.0, std::ceil(center + radius) + 1.0)));
}

}  // namespace

extern "C" {

NEON_EXPORT void neon_calibrate(
    const double* light,
    const double* dark,
    const double* flat,
    double* output,
    std::size_t size) {
  for (std::size_t index = 0; index < size; ++index) {
    output[index] = std::abs(flat[index]) > 1e-12
                        ? (light[index] - dark[index]) / flat[index]
                        : 0.0;
  }
}

NEON_EXPORT void neon_calibrate_f32(
    const float* light,
    const float* dark,
    const float* flat,
    float* output,
    std::size_t size) {
  for (std::size_t index = 0; index < size; ++index) {
    output[index] = std::abs(flat[index]) > 1e-12f
                        ? (light[index] - dark[index]) / flat[index]
                        : 0.0f;
  }
}

NEON_EXPORT double neon_aperture_sum(
    const double* data,
    std::size_t width,
    std::size_t height,
    double center_x,
    double center_y,
    double radius) {
  const double radius_squared = radius * radius;
  double total = 0.0;
  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      const double dx = static_cast<double>(x) - center_x;
      const double dy = static_cast<double>(y) - center_y;
      if (dx * dx + dy * dy <= radius_squared) {
        total += data[y * width + x];
      }
    }
  }
  return total;
}

NEON_EXPORT void neon_aperture_photometry_f32(
    const float* data,
    std::size_t width,
    std::size_t height,
    double center_x,
    double center_y,
    double aperture_radius,
    double annulus_inner,
    double annulus_outer,
    double* flux,
    double* background) {
  const double aperture_squared = aperture_radius * aperture_radius;
  const double annulus_inner_squared = annulus_inner * annulus_inner;
  const double annulus_outer_squared = annulus_outer * annulus_outer;
  const std::size_t x_start = clipped_start(center_x, annulus_outer);
  const std::size_t x_end = clipped_end(center_x, annulus_outer, width);
  const std::size_t y_start = clipped_start(center_y, annulus_outer);
  const std::size_t y_end = clipped_end(center_y, annulus_outer, height);
  std::vector<float> annulus_values;
  annulus_values.reserve(
      static_cast<std::size_t>(std::ceil(annulus_outer * annulus_outer * 3.2)));
  double aperture_total = 0.0;
  std::size_t aperture_count = 0;
  for (std::size_t y = y_start; y < y_end; ++y) {
    for (std::size_t x = x_start; x < x_end; ++x) {
      const double dx = static_cast<double>(x) - center_x;
      const double dy = static_cast<double>(y) - center_y;
      const double distance_squared = dx * dx + dy * dy;
      const float value = data[y * width + x];
      if (!std::isfinite(value)) {
        continue;
      }
      if (distance_squared <= aperture_squared) {
        aperture_total += static_cast<double>(value);
        ++aperture_count;
      }
      if (distance_squared >= annulus_inner_squared &&
          distance_squared <= annulus_outer_squared) {
        annulus_values.push_back(value);
      }
    }
  }
  *background = median(annulus_values);
  *flux = aperture_total - *background * static_cast<double>(aperture_count);
}

NEON_EXPORT double neon_source_fwhm_f32(
    const float* data,
    std::size_t width,
    std::size_t height,
    double center_x,
    double center_y,
    std::size_t radius) {
  const std::size_t center_x_rounded =
      static_cast<std::size_t>(
          std::max(static_cast<long long>(std::nearbyint(center_x)), 0LL));
  const std::size_t center_y_rounded =
      static_cast<std::size_t>(
          std::max(static_cast<long long>(std::nearbyint(center_y)), 0LL));
  const std::size_t x_start =
      center_x_rounded > radius ? center_x_rounded - radius : 0;
  const std::size_t x_end = std::min(width, center_x_rounded + radius + 1);
  const std::size_t y_start =
      center_y_rounded > radius ? center_y_rounded - radius : 0;
  const std::size_t y_end = std::min(height, center_y_rounded + radius + 1);
  if ((x_end - x_start) * (y_end - y_start) < 25) {
    return NAN;
  }
  std::vector<float> finite_values;
  finite_values.reserve((x_end - x_start) * (y_end - y_start));
  for (std::size_t y = y_start; y < y_end; ++y) {
    for (std::size_t x = x_start; x < x_end; ++x) {
      const float value = data[y * width + x];
      if (std::isfinite(value)) {
        finite_values.push_back(value);
      }
    }
  }
  if (finite_values.empty()) {
    return NAN;
  }
  const double background = median(finite_values);
  double total = 0.0;
  double weighted_x = 0.0;
  double weighted_y = 0.0;
  for (std::size_t y = y_start; y < y_end; ++y) {
    for (std::size_t x = x_start; x < x_end; ++x) {
      const float value = data[y * width + x];
      const double weight =
          std::isfinite(value)
              ? std::max(static_cast<double>(value) - background, 0.0)
              : 0.0;
      total += weight;
      weighted_x += static_cast<double>(x) * weight;
      weighted_y += static_cast<double>(y) * weight;
    }
  }
  if (total <= 0.0) {
    return NAN;
  }
  const double centroid_x = weighted_x / total;
  const double centroid_y = weighted_y / total;
  double variance_x = 0.0;
  double variance_y = 0.0;
  for (std::size_t y = y_start; y < y_end; ++y) {
    for (std::size_t x = x_start; x < x_end; ++x) {
      const float value = data[y * width + x];
      const double weight =
          std::isfinite(value)
              ? std::max(static_cast<double>(value) - background, 0.0)
              : 0.0;
      const double dx = static_cast<double>(x) - centroid_x;
      const double dy = static_cast<double>(y) - centroid_y;
      variance_x += dx * dx * weight;
      variance_y += dy * dy * weight;
    }
  }
  return 2.35482 * std::sqrt(std::max((variance_x + variance_y) / (2.0 * total), 0.0));
}

}
