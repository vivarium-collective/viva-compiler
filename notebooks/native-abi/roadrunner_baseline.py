import roadrunner, math, time
sbml='''<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="decay" timeUnits="second" extentUnits="mole" substanceUnits="mole"><listOfCompartments><compartment id="c" size="1" constant="true" spatialDimensions="3"/></listOfCompartments><listOfSpecies><species id="A" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/><species id="B" compartment="c" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies><listOfParameters><parameter id="k" value="0.5" constant="true"/></listOfParameters><listOfReactions><reaction id="r" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>k</ci><ci>A</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>'''
r=roadrunner.RoadRunner(sbml)
r.integrator.absolute_tolerance=1e-11
r.integrator.relative_tolerance=1e-9
t=0.;err=0.;start=time.perf_counter()
assert list(r.model.getFloatingSpeciesIds()) == ["A","B"]
for i in range(1000):
    t=r.oneStep(t,0.01)
    a,b=r.model.getFloatingSpeciesConcentrations()
    err=max(err,abs(a-math.exp(-.5*t)),abs(a+b-1))
print('RoadRunner',roadrunner.__version__,'t',t,'max error',err,'wall seconds',time.perf_counter()-start)
assert err < 1e-6
