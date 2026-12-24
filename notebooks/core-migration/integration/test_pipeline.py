import numpy as np
from demo.spatial_model import make_core,build_tissue,simulate
from process_bigraph.document_audit import audit_document

def test_tissue_full_pipeline():
    core=make_core()
    a=build_tissue(core,feedback=8.0)
    assert a.realization, a.receipt.findings
    assert len(a.receipt.trace)==4
    assert build_tissue(core,feedback=8.0).realization.id==a.realization.id
    t,scan,comp=simulate(core,a.realization,"scan")
    _,heap,_=simulate(core,a.realization,"heap")
    assert len(comp.edge_paths)==6
    assert len(t)==51
    assert comp.state["global_time"]==10.0
    assert comp._contract_enforcer.checked==150
    for x,y in zip(scan,heap):
        for k in ("nutrient","signal","epithelial","immune"):
            np.testing.assert_allclose(x[k],y[k],rtol=0,atol=1e-12)
            assert np.min(x[k])>=-1e-12
        assert abs(x["total"]-scan[0]["total"])<1e-10
    b=build_tissue(core,feedback=0.0)
    assert b.realization.id!=a.realization.id
    _,control,_=simulate(core,b.realization,"scan")
    assert control[-1]["epithelial"].sum()>scan[-1]["epithelial"].sum()

def test_spatial_runtime_predicates_checked():
    core=make_core(); r=build_tissue(core)
    assert r.realization, r.receipt.findings
    _,_,comp=simulate(core,r.realization,duration=1.0)
    enforcer=comp._contract_enforcer
    assert enforcer.checked==15
    assert not enforcer.skipped and not enforcer.violations
