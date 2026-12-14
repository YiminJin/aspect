"""Call the unmodified native reconstruction on three controlled donor states."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]/"phase-handoff-and-history/history"))
import build


def instrument(source):
    anchor = "auto bounds = mobile_strain.source_bounds;"
    probe = (here/"entry.inc").read_text()
    return "#include <fstream>\n"+build.replace_once(source, anchor, anchor+"\n"+probe)


if __name__ == "__main__":
    build.instrument = instrument
    build.build_probe(*(Path(arg).resolve() for arg in sys.argv[1:]))
