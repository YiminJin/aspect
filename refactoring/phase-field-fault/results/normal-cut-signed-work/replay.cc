/* Frozen Stage 12 operator. No Simulator acceptance in this program. */
#include "arithmetic.h"
#include <array>
#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>

using namespace aspect::GrowingFault::precision;

struct Cut
{
  Real b=0,C=0;
  Solution returned;
};

int main(int argc,char **argv)
{
  if (argc!=2)
    return 2;
  std::ifstream in(argv[1]);
  std::vector<std::array<double,46>> samples;
  std::array<double,46> p;
  std::array<Cut,48> cuts={};
  const auto point=[](const auto &row)
  {
    return predict(row[11],2*row[17],2*row[23],row[8],row[7],row[6],row[5]);
  };
  while (in>>p[0])
    {
      for (unsigned int j=1; j<p.size(); ++j)
        in>>p[j];
      samples.push_back(p);
      auto &cut=cuts.at(p[0]);
      const auto data=point(p);
      const Real w=Real(p[3])/p[4];
      cut.b+=w*data.free_rate;
      cut.C+=w*data.mobility;
    }
  if (samples.size()!=1536)
    return 3;
  Real line=0,bulk=0,cast=0,separated=0,absolute=0;
  for (const auto &row:samples)
    {
      auto &cut=cuts.at(row[0]);
      if (cut.returned.slope==0)
        {
          cut.returned=balance(cut.b,cut.C,row[9],row[5]);
          line+=2*Real(row[5])*row[4]*cut.returned.speed*cut.returned.force;
          std::cout << row[0] << ' ' << decimal(cut.returned.speed) << ' ' << decimal(cut.returned.force) << '\n';
        }
      const auto data=point(row);
      const auto f=cut.returned.force;
      const Real product=2*Real(row[5])*row[3]*f;
      bulk+=product*data.rate(f);
      absolute+=fabsq(product*data.rate(f));
      cast+=product*static_cast<double>(data.rate(f));
      // Cheaper split in double, retaining both terms in the final sum.
      const double mu=data.mobility, C=cut.C;
      const double redistribution=static_cast<double>(data.free_rate)-mu*(double(cut.b)/C);
      separated+=product*(Real(redistribution)+mu*double(cut.returned.speed)/C);
    }
  for (auto value:{line,bulk,absolute,cast,separated})
    std::cerr << decimal(value) << '\n';
  return fabsq(bulk-line)>1.e-11*fmaxq(1.e-12,fabsq(line));
}
