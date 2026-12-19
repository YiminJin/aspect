// Diagnostic fragment included inside Growth in a private Release build.
// Both the original search and the physical grant tests remain in force.
// Return the time of a separately solved low inside the admissible band.
double interior_low(Problem                                 &p,
                    const double                             proposed,
                    const std::shared_ptr<StationaryGrowth> &low,
                    const std::shared_ptr<StationaryGrowth> &high)
{
  const auto directory=p.system.sim.get_output_directory();
  const double start=p.old.endpoint.time;
  const double left=low->endpoint.time;
  const double right=high->endpoint.time;
  const double interval=p.layout.band.seed->targets[p.old.target]-start;
  const auto a=minimum(p,low->endpoint);
  const auto b=minimum(p,high->endpoint);
  const auto original_ties=low->ties;
  write_pair(directory+"original-low.bin",*low);
  write_pair(directory+"search-high.bin",*high);

  // Repeat both bounding probes from the same parent. No accepted history
  // is installed here. Retain the fields for independent row integration.
  const auto repeat_low=probe(p,left);
  const auto repeat_high=probe(p,right);
  grant(p,*repeat_low,repeat_high);
  AssertThrow(repeat_low->ties==original_ties,ExcMessage("Different repeated ties."));
  write_pair(directory+"repeat-low.bin",*repeat_low);
  write_pair(directory+"repeat-high.bin",*repeat_high);

  constexpr long double aim=1.e-13L;
  double time=left;
  if (a<aim/2)
    {
      // Invert the secant of the normalized unformed row. Round to a
      // representable earlier clock, then test the actual nonlinear solve.
      time=std::min(std::nextafter(left,start),double(left-(aim-a)*(right-left)/(a-b)));
      AssertThrow(time>start && right-time<2.e-6*(proposed-start),
                  ExcMessage("No interior clock in the original width budget."));
    }
  const auto candidate=probe(p,time);
  require_isolated_entry(p,candidate->midpoint,
                         minimum(p,candidate->midpoint)>=-p.surface.tolerance/p.surface.mass);
  const auto margin=minimum(p,candidate->endpoint);
  AssertThrow(margin>=aim/2 && margin<2.e-9,ExcMessage("Unresolved interior low."));
  grant(p,*candidate,high);
  AssertThrow(candidate->ties==original_ties,ExcMessage("Interior trial changed the entry rows."));
  write_pair(directory+"selected-low.bin",*candidate);

  // Reproduce the witness that will be issued by the ordinary repeat.
  const auto witness=probe(p,std::min(start+interval,time+1.e-6*interval));
  write_pair(directory+"selected-high.bin",*witness);
  AssertThrow(minimum(p,witness->endpoint)<0,ExcMessage("Missing negative witness."));
  return time;
}
