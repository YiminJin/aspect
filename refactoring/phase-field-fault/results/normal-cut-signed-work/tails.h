/* Private, one Simulator per process, fixed Cartesian cells. The double
 * fields remain the leading parts of the physical values in the material. */
#pragma once
namespace aspect::GrowingFault::precision
{
  // Low parts of shear stress (Pa), tensor A_xy, signed and absolute shear.
  using Tail = std::array<double,4>;
  using Tails = std::map<std::string,std::vector<Tail>>;
  inline Tails accepted, pending;
}
