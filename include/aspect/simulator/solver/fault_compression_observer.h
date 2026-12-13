// This file is part of ASPECT, distributed under the GNU GPL v2 or later.
#ifndef _aspect_simulator_solver_fault_compression_observer_h
#define _aspect_simulator_solver_fault_compression_observer_h

#include <aspect/global.h>
#include <deal.II/grid/cell_id.h>

namespace aspect
{
  /** Optional monitor implemented by the loading provider. Native samples
   * are rank-local. finish() collectively stages a successful midpoint observation
   * or immediately records a rejection. The step clock identifies the endpoint.
   * Off-quadrature probes use exactly the same iterate and relaxed parent. */
  template <int dim> class FaultCompressionObserver
  {
    public:
      virtual ~FaultCompressionObserver() = default;
      /** Clear any unaccepted observations before rebuilding the attempt. */
      virtual void discard_pending() const = 0;
      /** Publish the staged observation collectively after material promotion. */
      virtual void publish_pending() const = 0;
      virtual void begin_evaluation() const = 0;
      virtual void native(const Point<dim> &, const CellId &, unsigned int,
                          double raw, double pressure, double minus_tau_nn) const = 0;
      virtual std::vector<Point<dim>> probe_positions() const = 0;
      virtual void probe(unsigned int, const Point<dim> &, const CellId &,
                         double raw, double pressure, double minus_tau_nn) const = 0;
      virtual bool needs_record(bool accepted) const = 0;
      virtual std::string accepted_compression() const = 0;
      virtual void finish(const std::string &outcome) const = 0;
  };
}
#endif
