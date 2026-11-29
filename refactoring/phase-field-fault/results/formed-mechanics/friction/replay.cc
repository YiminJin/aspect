// Offline bitwise replay of a particular ASPECT installation's exported laws.
// The test plugin runs once when --validate loads additional shared libraries.
#include <aspect/material_model/rheology/rate_and_state_friction.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <stdexcept>

namespace
{
  bool replay()
  {
    using aspect::MaterialModel::Rheology::RateAndStateFriction;
    // Run from a fresh directory. Each printed %a includes all binary64 bits.
    auto input = std::fopen("inputs.hex", "r");
    auto output = std::fopen("responses.hex", "wx");
    if (!input || !output)
      throw std::runtime_error("Expected inputs.hex and a fresh responses.hex.");
    RateAndStateFriction law;
    double free_rate, mobility, age, h, pressure;
    unsigned int count = 0;
    for (;;)
      {
        const int fields = std::fscanf(input, "%la %la %la %la %la %la %la %la %la %la %la",
                                       &law.reference_coefficient, &law.direct_effect, &law.evolution_effect,
                                       &law.reference_speed, &law.slip_distance, &law.damping,
                                       &free_rate, &mobility, &age, &h, &pressure);
        if (fields == EOF) break;
        if (fields != 11)
          throw std::runtime_error("Incomplete signed-root input.");
        for (double sign : {-1.,1.})
          {
            const auto root = law.solve_strip(sign*free_rate, mobility, age, h, pressure);
            const double speed = std::abs(root.rate);
            const double stage_age = law.advance_age(speed, age, h);
            std::fprintf(output, "%u %a %a %a %a ", count, sign, root.rate, root.resistance, root.slope);
            if (speed > 0.)
              {
                const auto fixed = law.resistance(speed, stage_age, pressure);
                std::fprintf(output, "%a %a %a ", fixed.traction, fixed.speed_derivative, fixed.compression_derivative);
              }
            else
              std::fputs("- - - ", output);
            std::fprintf(output, "%a\n", stage_age);
          }
        ++count;
      }
    std::fclose(input);
    if (std::fclose(output) != 0 || count == 0)
      throw std::runtime_error("Could not write complete signed-root responses.");
    return true;
  }
  const bool completed = replay();
}
