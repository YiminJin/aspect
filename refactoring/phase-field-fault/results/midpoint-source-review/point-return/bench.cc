#include <array>
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace aspect::GrowingFault;

struct Input {
  MaxwellState parent;
  Stress increment, plane;
  double phase, h, resistance;
};

int main(int argc, char **argv) {
  const CohesiveMaxwell law{3.e10, 1.e13, 8.};
  // Vary the incoming deviatoric stress, cohesive strain and slip-plane
  // direction.
  std::vector<Input> points(4096);
  for (unsigned int i = 0; i < points.size(); ++i) {
    const double z = (i + .5) / points.size();
    auto &p = points[i];
    const double c = std::cos(2. * z), s = std::sin(2. * z);
    p.plane[0][0] = -s * c;
    p.plane[1][1] = s * c;
    p.plane[0][1] = .5 * (c * c - s * s);
    p.phase = (i % 19 == 0 ? 0. : i % 23 == 0 ? 1. : z);
    p.h = 1.e-6 + 1.e-3 * z;
    p.resistance = 24.e6 * (2. * z - 1.);
    p.parent.stress[0][0] = 3.e6 * z;
    p.parent.stress[1][1] = -5.e6 * z;
    p.parent.stress[2][2] = 2.e6 * z;
    p.parent.stress[0][1] = 8.e6 * (1. - z);
    p.parent.cohesive_strain = 3.e-5 * p.phase * p.plane;
    p.increment[0][0] = 2.e-8 * z;
    p.increment[1][1] = -3.e-8 * z;
    p.increment[2][2] = 1.e-8 * z;
    p.increment[0][1] = 2.e-8 * (.5 - z);
  }
  const bool verify = argc == 2 && std::strcmp(argv[1], "values") == 0;
  double checksum = 0.;
  const auto start = std::chrono::steady_clock::now();
  for (unsigned int n = 0; n < (verify ? 1U : 512U); ++n)
    for (const auto &p : points) {
#ifdef EAGER_RETURN
      const auto r = law.response(p.parent, p.increment, p.phase, p.h, p.plane,
                                  p.resistance);
      (void)law.derivative(r, {}, 0., p.h, p.plane, 1.);
#else
      const auto r = law.response(p.parent, p.increment, p.phase, p.h, p.plane,
                                  p.resistance, 0.,
                                  CohesiveMaxwell::ResponseMode::physical);
#endif
      checksum += r.stress[0][0] * 1.e-7 + r.cohesive_strain[0][1] + r.rate +
                  r.driving * 1.e-7;
      if (verify) {
        for (const auto &v : {r.stress, r.cohesive_strain})
          std::fwrite(v.begin_raw(), sizeof(double), v.n_independent_components,
                      stdout);
        const std::array<double, 5> scalars{
            {r.rate, r.driving, r.fraction, r.force, r.driving_factor}};
        std::fwrite(scalars.data(), sizeof(double), scalars.size(), stdout);
      }
    }
  const double sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  if (!verify)
    std::printf("%.9f %.17g\n", sec, checksum);
}
