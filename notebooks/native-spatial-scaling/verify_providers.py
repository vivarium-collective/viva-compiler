"""Numerical cross-checks against existing Viva providers, independent of scheduler parity."""
from scale_model import *
from process_bigraph.native.bridge import Kernel
from pbg_lammps.model import LammpsModel,LammpsModelProcess,register_model
from viva_tellurium import TelluriumProcess
from tempfile import TemporaryDirectory
from scipy.linalg import expm

class ReferencePlugin(LammpsModel):
    def build_data(self,params):self.params=params;return params["script"],""
    def build_script(self,params,data):return Path(data).read_text()
    def ports(self):return {"control":"overwrite[array[(8),float]]"},{"positions":"overwrite[array[64|2,float]]","types":"overwrite[array[(64),integer[64]]]","tick":"overwrite[integer]"}
    def on_step(self,lmp,inputs,interval):
        for j,v in enumerate(inputs["control"]):lmp.command(f"variable c{j} equal {v:.17g}")
    def read_observables(self,lmp):
        n=int(lmp.get_natoms())
        return {"positions":np.ctypeslib.as_array(lmp.gather_atoms("x",1,3)).reshape(n,3)[:,:2].copy()%8.,
          "types":np.ctypeslib.as_array(lmp.gather_atoms("type",0,1)).copy().astype(np.int64),
          "tick":int(lmp.get_thermo("step"))}

def verify():
    p=Params(side=8,grid=4,blocks=1);core=core_for()
    with TemporaryDirectory() as t:
        init,cfg,assets=write_assets(p,t)
        # Same real LAMMPS script using the existing general LammpsModelProcess.
        register_model("native-scale-reference",ReferencePlugin)
        md=LammpsModelProcess({"model":"native-scale-reference","params":{"script":assets[1]}},core)
        k=Kernel(BUILD/"liblammps.so",cfg["md"])
        try:
            a0=md.initial_state();b0=k.read("positions",("f64",(p.n,2)))
            assert np.array_equal(a0["positions"],b0)
            a=md.update({"control":init["control"]},p.interval)
            k.bind("control",init["control"],("f64",(8,)),0);k.advance(0,p.block)
            b=k.read("positions",("f64",(p.n,2)))
            md_error=float(np.max(np.abs(a["positions"]-b)))
        finally:md.close();k.close()
        k=Kernel(BUILD/"libspatio.so",cfg["reaction"])
        try:
            for key,sig in face("reaction",p.grid,p.n)["inputs"].items():k.bind(key,init[key],sig,0)
            k.advance(0,p.block);r=k.read("reacted",("f64",(3,p.grid,p.grid)))
        finally:k.close()
        occ=init["occupancy"];errs=[];rr_err=[]
        for y in range(p.grid):
            for x in range(p.grid):
                u=p.rate1*2*p.grid**2/p.n*occ[0,y,x];v=p.rate2*2*p.grid**2/p.n*occ[1,y,x]
                expected=expm(np.array([[-u,0,0],[u,-v,0],[0,v,0]])*p.interval)@init["fields"][:,y,x]
                errs.append(float(np.max(np.abs(expected-r[:,y,x]))))
                if y==0 and x<3:
                    # Independent real RoadRunner solve through viva-tellurium.
                    ant="model r()\n A -> B; k1*A;\n B -> C; k2*B;\n A=1; B=0; C=0; k1=1; k2=1;\nend"
                    rr=TelluriumProcess({"model":ant,"model_format":"antimony","bulk_species":True,
                         "absolute_tolerance":1e-11,"relative_tolerance":1e-9},core)
                    rr._build()
                    vals=dict(zip(("A","B","C"),init["fields"][:,y,x]))
                    q=rr.update({"species":np.array([vals[n] for n in rr._species_ids]),"parameters_in":{"k1":float(u),"k2":float(v)}},p.interval)
                    rr_result=dict(zip(rr._species_ids,q["species"]))
                    rr_err.append(float(np.max(np.abs(np.array([rr_result[n] for n in ("A","B","C")])-r[:,y,x]))))
        k=Kernel(BUILD/"libspatio.so",cfg["diffusion"])
        try:
            k.bind("reacted",r,("f64",(3,p.grid,p.grid)),p.block)
            k.bind("reaction_tick",p.block,("i64",()),p.block);k.advance(0,p.block)
            d=k.read("fields",("f64",(3,p.grid,p.grid)))
        finally:k.close()
        # Compare independent NumPy implementation with released Spatio-Flux 1.5.5 explicit operator.
        # Current repository main uses FiPy; it is deliberately a distinct solver.
        leaf=distribution("spatio-flux").locate_file("spatio_flux/processes/diffusion_advection.py")
        spec=importlib.util.spec_from_file_location("explicit_transport",leaf);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        op=m.DiffusionAdvection({"n_bins":(p.grid,p.grid),"bounds":(p.L,p.L),
          "diffusion_coeffs":{"A":p.diffusion,"B":p.diffusion*.75,"C":p.diffusion*.6},
          "boundary_conditions":{"default":{"x":{"type":"periodic"},"y":{"type":"periodic"}}},"clip_negative":False},core)
        fields=dict(zip("ABC",r));delta=op.update({"fields":fields},p.interval)["fields"]
        expected=np.stack([fields[z]+delta[z] for z in "ABC"]);d_err=float(np.max(np.abs(d-expected)))
        data={"existing_viva_lammps_max_position_error":md_error,"scipy_matrix_exp_max_error":max(errs),
           "existing_viva_tellurium_max_error_3_voxels":max(rr_err),"released_spatio_flux_explicit_max_error":d_err,
           "released_spatio_flux_version":version("spatio-flux"),"scope":"Current Spatio-Flux main uses implicit FiPy; native explicit is not a substitute for its general solver."}
        assert md_error<1e-10 and max(errs)<1e-10 and max(rr_err)<1e-7 and d_err<1e-10,data
        return data
if __name__=="__main__":
    result=verify();Path("evidence/provider-checks.json").write_text(json.dumps(result,indent=2));print(result)
