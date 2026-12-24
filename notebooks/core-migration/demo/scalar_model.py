"""Inspectable scalar fixture for the strict binder; no hidden simulation code."""
from bigraph_schema.contract import ProcessContract
from process_bigraph import Process, allocate_core

FACE={"inputs":{"feed":"float"},"outputs":{"product":"float"}}
CONTRACT=ProcessContract(summary="Empirical production rate from available feed",
    face=FACE,coupling={"inputs":{"feed":{"quantity":"feed","mode":"read"}},
                       "outputs":{"product":{"quantity":"product","mode":"delta"}}})

class Linear(Process):
    contract=CONTRACT
    config_schema={"factor":{"_type":"float","_default":2.0}}
    initialized=0
    def initialize(self,config): type(self).initialized+=1
    def inputs(self):return FACE["inputs"]
    def outputs(self):return FACE["outputs"]
    def update(self,state,interval):
        return {"product":self.config["factor"]*state["feed"]*interval}

class Saturating(Linear):
    def update(self,state,interval):
        return {"product":self.config["factor"]*state["feed"]/(1+state["feed"])*interval}

class BadHandler(Linear):
    contract=None
    def outputs(self):return {"product":"float","extra":"float"}

class DynamicSignature(Process):
    config_schema={"port":{"_type":"string","_default":"feed"}}
    @classmethod
    def static_face(cls,config):
        return {"inputs":{config.get("port","feed"):"float"},"outputs":{}}
    def inputs(self):return {self.config["port"]:"float"}

def make_core():
    c=allocate_core(strict=True)
    c.register_contract("ProductionFace", CONTRACT)
    for cls in (Linear,Saturating,BadHandler,DynamicSignature):
        c.register_link(cls.__name__,cls)
    return c

def model():
    return {"reactor":{"feed":{"_type":"float","_default":2.0},
                       "product":{"_type":"float","_default":0.0},
                       "production":{"_type":"process",
                                     "address":{"_type":"site","_sort":"ProductionFace"},
                                     "config":{},"interval":1.0,
                                     "inputs":{"feed":["feed"]},"outputs":{"product":["product"]}}}}

def semantics():
    return {("reactor","feed"):{"quantity":"feed"},("reactor","product"):{"quantity":"product"}}
