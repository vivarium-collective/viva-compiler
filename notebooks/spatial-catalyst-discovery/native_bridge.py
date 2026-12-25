"""Small ctypes bridge to existing native ABI. Python remains scheduler."""
import ctypes as C
from pathlib import Path
import numpy as np
class View(C.Structure):
    _fields_=[("dtype",C.c_uint32),("rank",C.c_uint32),("shape",C.c_uint64*4),
              ("generation",C.c_uint64),("bytes",C.c_uint64),("data",C.c_void_p)]
Err=C.POINTER(C.c_char); Sz=C.c_size_t; H=C.c_void_p
class API(C.Structure):
    _fields_=[("version",C.c_uint32),("size",C.c_uint32),("name",C.c_char_p),
              ("create",C.CFUNCTYPE(H,C.c_char_p,Err,Sz)),
              ("advance",C.CFUNCTYPE(C.c_int,H,C.c_uint64,C.c_uint64,Err,Sz)),
              ("read",C.CFUNCTYPE(C.c_int,H,C.c_char_p,C.POINTER(View),Err,Sz)),
              ("bind",C.CFUNCTYPE(C.c_int,H,C.c_char_p,C.POINTER(View),Err,Sz)),
              ("close",C.CFUNCTYPE(None,H))]
LIB=Path(__file__).parent/"native/libcatalyst.so"
class NativeKernel:
    def __init__(self,path):
        self.lib=C.CDLL(str(LIB));self.lib.viva_get_module_v1.restype=C.POINTER(API)
        self.api=self.lib.viva_get_module_v1().contents
        if self.api.version!=1 or self.api.size!=C.sizeof(API):raise RuntimeError("ABI mismatch")
        self.err=C.create_string_buffer(2048);self.h=self.api.create(str(path).encode(),self.err,len(self.err))
        if not self.h:raise RuntimeError(self.err.value.decode())
        self.tick=0
    def call(self,method,*args):
        self.err.value=b""
        if method(self.h,*args,self.err,len(self.err)):raise RuntimeError(self.err.value.decode())
    def snapshot(self):
        out={}
        for p,shape in [("positions",(64,2)),("md_time",())]:
            v=View();self.call(self.api.read,p.encode(),C.byref(v))
            if v.dtype!=2 or tuple(v.shape[:v.rank])!=shape or v.generation!=self.tick or v.bytes!=8*int(np.prod(shape)) or not v.data:raise RuntimeError("invalid ABI view")
            a=np.ctypeslib.as_array(C.cast(v.data,C.POINTER(C.c_double)),shape=(int(np.prod(shape)),)).copy()
            out[p]=a.reshape(shape) if shape else float(a[0])
        return out
    def advance(self,force,ticks):
        a=np.ascontiguousarray(force,dtype=np.float64)
        if a.shape!=(4,):raise ValueError("force shape")
        v=View(2,1,(C.c_uint64*4)(4,0,0,0),self.tick,a.nbytes,a.ctypes.data)
        self.call(self.api.bind,b"force",C.byref(v))
        self.call(self.api.advance,self.tick,self.tick+ticks);self.tick+=ticks
        return self.snapshot()
    def close(self):
        if self.h:self.api.close(self.h);self.h=None
