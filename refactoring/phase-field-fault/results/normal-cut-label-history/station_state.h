/* Private replicated station history in the material. One Simulator per
 * process, stationary horizontal grid. The original law owns the only age. */
#pragma once
namespace aspect::GrowingFault::station
{
  // x and the leading and trailing parts of I-U, all in metres.
  using Inventory = std::array<double,3>;
  inline std::vector<Inventory> accepted, pending;
}
