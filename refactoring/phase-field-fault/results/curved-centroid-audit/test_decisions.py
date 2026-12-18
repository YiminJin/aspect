"""Negative controls for suffixes, incomplete measurements and invalid mirrors."""
from pathlib import Path
import tempfile

from archive import jobs,archived,table,previous
from decide import decide,check_mirror,matched_flat
from records19b2 import opposite


def test():
    assert matched_flat("3_p_0_q")=="3_f_0_split_q"
    assert matched_flat("3_p_0")=="3_f_0_split"
    assert matched_flat("3_p_-1")=="3_f_-1"
    assert opposite("3_p_0_q")=="3_m_0_q"
    assert opposite("3_p_1")=="3_m_-1"
    assert opposite("3_f_0_split_q")=="3_f_0_split_q"
    names = archived+list(jobs.values())
    rows = {(name,side):([side*(int("_m_" in name)-int("_p_" in name))],0.)
            for name in names for side in (-1,1)}
    with tempfile.TemporaryDirectory() as folder:
        def accepts(values):
            label = "normal"
            decide(Path(folder),names,{label:0.},{("t40",label,0.):values})
            row, = table(Path(folder)/"tests.csv")
            return row["clears"]=="1"
        assert accepts(rows)
        for name in ("3_p_0_q","3_m_0_q","3_f_0_split_q","3_f_0_split","4_m_-1","4_f_1"):
            incomplete = rows.copy()
            del incomplete[name,-1]
            assert not accepts(incomplete)
        assert not accepts({**rows,("3_m_1",1):([float("nan")],0.)})
        assert not accepts({**rows,("4_f_1",-1):([.50],0.)})  # strict inequality
    actual, = table(previous/"data/mirror-3_p_0.csv")
    check_mirror(actual,"3_p_0",401)
    for field,value in (("minus","3_m_1"),("stages",802),("d",1.e-6)):
        try:
            check_mirror({**actual,field:value},"3_p_0",401)
        except AssertionError:
            continue
        raise AssertionError(field)


if __name__=="__main__":
    test()
