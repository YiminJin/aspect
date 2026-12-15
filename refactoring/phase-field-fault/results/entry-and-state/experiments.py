"""Physical schedules. MPa, micrometres, seconds and J/m²."""
from dataclasses import dataclass

K = 1.445
cohesion = 85.
radiation = 4.2031734e-6
pressure = 70.
a,b = .0137,.0156
delay = .0005


@dataclass(frozen=True)
class Case:
    law: str
    slope: float
    clock: str
    pause: float = 0.
    dwell: float = 0.

    @property
    def formation(self):
        return 85. if self.law=="A" else 127.

    @property
    def initial(self):
        return 1.+(42./self.slope if self.clock=="older" else 0.)

    def metadata(self):
        return dict(law=self.law,clock=self.clock,slope=self.slope,pause=self.pause,dwell=self.dwell)

    def segments(self):
        # Before formation slip, damage, friction and age are absent.
        if self.pause>self.formation:
            yield self.formation,self.slope,(self.pause-self.formation)/self.slope
            yield self.pause,0.,self.dwell
            yield self.pause,self.slope,(160-self.pause)/self.slope
        else:
            yield self.formation,self.slope,(160-self.formation)/self.slope

    def formed_at(self):
        return self.formation/self.slope+(self.dwell if self.pause<=self.formation else 0.)


def cases():
    pauses = ((0.,0.),(80.,100.),(125.,1.),(125.,10.),(125.,100.),(129.,100.))
    for clock in ("formation","delay"):
        for law in ("A","B"):
            for stress,duration in pauses:
                yield Case(law,500.,clock,stress,duration)
            yield Case(law,10.,clock)
    for stress,duration in pauses:
        yield Case("B",500.,"older",stress,duration)
    yield Case("B",10.,"older")
