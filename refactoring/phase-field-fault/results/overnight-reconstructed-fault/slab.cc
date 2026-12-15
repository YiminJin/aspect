/* One column with a prescribed wall history. Output physical endpoints,
 * independent samples and Q2 traces for the two-dimensional box. */
#include "slab.h"
#include <fstream>
#include <iomanip>
#include <iostream>

int main()
{
  slab::Section section;
  unsigned int cells;
  std::cin >> cells;
  section.cells.resize(cells);
  for (auto &x:section.nodes)
    std::cin >> x;
  for (auto &w:section.weights)
    std::cin >> w;
  for (auto &cell:section.cells)
    for (auto &d:cell.damage)
      std::cin >> d;
  section.solve_moments();
  slab::MaterialState initial;
  bool signed_law;
  std::cin >> signed_law >> initial.slip >> initial.age >> initial.wall;
  auto parent=section.equilibrium(initial);
  if (!signed_law)
    parent.reaction=0.;
  const double dz=slab::height/cells;
  std::ofstream points("states"),sides("side");
  std::cout << std::setprecision(17);
  points << std::setprecision(17);
  sides << std::setprecision(17);
  double dt=0.,wall=0.;
  unsigned int i=0;
  do
    {
      const auto solution=i ? section.advance(parent.state,dt,wall,signed_law) :
                          slab::Step {parent,0.,0.,parent.state.age};
      const auto &end=solution.end;
      std::cout << section.compliance_length << ' ' << solution.rate << ' ' << solution.traction
                << ' ' << solution.midpoint_age << ' ' << end.state.slip << ' ' << end.state.age
                << ' ' << end.state.wall << ' ' << end.reaction << ' ' << end.instantaneous_rate << '\n';
      double velocity=0.;
      if (i)
        sides << 0.;
      for (const auto &cell:section.cells)
        {
          auto change=[&](double x)
          {
            return (section.fields(cell,x,end)[0]-section.fields(cell,x,parent)[0])/dt;
          };
          if (i)
            {
              const double mean=change(0.);
              const double slope=(change(1.)-change(-1.))/2.;
              sides << ' ' << velocity+dz*(mean/2.-slope/4.);
              velocity+=dz*mean;
              sides << ' ' << velocity;
            }
          auto sample=[&](double x)
          {
            const auto values=section.fields(cell,x,end);
            points << values[0] << ' ' << values[1] << ' ' << values[2] << '\n';
          };
          for (const auto x:section.nodes)
            sample(x);
          for (const double x :
          {
            -1.,-.51,0.,.39,1.
          })
          sample(x);
        }
      if (i)
        sides << '\n';
      // The next solve reads the serialized independent data.
      std::ofstream restart("restart",std::ios::binary);
      restart.write(reinterpret_cast<const char *>(&end.state),sizeof(end.state));
      restart.close();
      std::ifstream stream("restart",std::ios::binary);
      slab::MaterialState resumed;
      if (!stream.read(reinterpret_cast<char *>(&resumed),sizeof(resumed)))
        return 1;
      parent=section.equilibrium(resumed);
      if (!signed_law)
        parent.reaction=0.;
      ++i;
    }
  while (std::cin >> dt >> wall);
}
