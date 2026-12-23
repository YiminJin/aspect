"""Explicit provenance of each continuous trajectory, with a ceiling on closed blocks."""
from hold_fe import root
from trials import archive

schedules = ("even0","even1","even2","shift0","shift1")
families = ("coarse","fine","mesh48","time48","native",*schedules)


def blocks(name, upto=None, location=root):
    """Take only accepted histories, never a failed proposal or a cross-mesh initial guess."""
    if name in ("mesh48","time48"):
        stop = upto or 32
        sequence = [archive/name/f"{j:02}" for j in range(10,17)]
        for j in range(17,stop+1):
            sequence.append(location/name/str(j))
        # The nested clock stops at a converged endpoint inside the last block.
        # Keep the verified prefix and only the accepted portion of its cold retry.
        if name=="time48" and stop==32:
            sequence.append(location/name/"32b")
        base = name
    elif name in ("coarse","fine"):
        sequence = [archive/name/f"{j:02}" for j in range(1,(upto or 23)+1)]
        base = name
    elif name=="native":
        sequence = [archive/name/("free-coarse15" if j==15 else f"coarse{j:02}") for j in range(1,17)]
        assert upto is None or upto<=18
        sequence.extend(location/name/("prefix18" if j==18 else f"coarse{j:02}") for j in range(17,(upto or 18)+1))
        base = name
    else:
        assert name in schedules and not upto
        base = "coarse"
        sequence = [archive/base/f"{j:02}" for j in range(1,21)]
        sequence.append(location/"origin/21")
        if name=="even2":
            sequence.append(location/"guard/even2")
        sequence.extend((location/"guarded"/name,location/"suffix"/name))
    for path in sequence:
        # Guard against the older sampling helper creating missing phases in an archive.
        assert path.is_absolute()
        for f in ("start.npz","end.npz","ledger.npz","history.npz","phase.npz","stages.csv.gz"):
            assert (path/f).is_file(),path/f
        if path.is_relative_to(location):
            assert (path/"complete").is_file() or path in (location/"guard/even2",location/"time48/32"),path
    return base,sequence


def describe(path, location=root):
    if path.is_relative_to(archive):
        return "20C10/"+str(path.relative_to(archive))
    return str(path.relative_to(location))
