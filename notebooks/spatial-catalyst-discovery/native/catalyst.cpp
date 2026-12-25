// Resident LAMMPS module using the existing process-bigraph C ABI v1.
#include "viva_module.h"
#include <lammps/library.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
struct Engine {
 void* lmp=nullptr; uint64_t tick=0; double tm=0; int n=0;
 double force[4]={}; std::vector<double> pos,raw;
 ~Engine(){if(lmp)lammps_close(lmp);}
};
void error(char* e,size_t n,const char* s){if(n)std::snprintf(e,n,"%s",s);}
void check(Engine* e){if(lammps_has_error(e->lmp)){char s[2048];lammps_get_last_error_message(e->lmp,s,sizeof(s));throw std::runtime_error(s);}}
void* create(const char* path,char* err,size_t cap){
 try{
  auto e=std::make_unique<Engine>();
  char a[]="catalyst",b[]="-screen",c[]="none",d[]="-log",f[]="none",g[]="-nocite";
  char* args[]={a,b,c,d,f,g};e->lmp=lammps_open_no_mpi(6,args,nullptr);
  if(!e->lmp)throw std::runtime_error("LAMMPS init failed");
  lammps_file(e->lmp,path);check(e.get());e->n=std::llround(lammps_get_natoms(e->lmp));
  if(e->n!=64)throw std::runtime_error("unexpected catalyst count");
  e->raw.resize(e->n*3);e->pos.resize(e->n*2);return e.release();
 }catch(const std::exception& e){error(err,cap,e.what());return nullptr;}
}
int bind(void* obj,const char* port,const viva_view* v,char* err,size_t cap){
 try {auto* e=(Engine*)obj;
 if(std::strcmp(port,"force")||v->dtype!=VIVA_F64||v->rank!=1||v->shape[0]!=4||v->bytes!=32||v->generation!=e->tick||!v->data)throw std::runtime_error("force face mismatch");
 auto* x=(const double*)v->data;for(int i=0;i<4;++i){if(!std::isfinite(x[i]))throw std::runtime_error("nonfinite force");e->force[i]=x[i];}
 return 0;}catch(const std::exception& e){error(err,cap,e.what());return 1;}
}
int advance(void* obj,uint64_t begin,uint64_t end,char* err,size_t cap){
 try{auto* e=(Engine*)obj;
 if(e->tick!=begin||end<=begin)throw std::runtime_error("noncontiguous ticks");
 const char* names[]={"ax","bx","ay","by"};
 for(int i=0;i<4;++i){char cmd[128];std::snprintf(cmd,sizeof(cmd),"variable %s equal %.17g",names[i],e->force[i]);lammps_command(e->lmp,cmd);check(e);}
 auto run="run "+std::to_string(end-begin)+" pre yes post no";lammps_command(e->lmp,run.c_str());check(e);
 e->tick=end;
 e->tm=end*(*static_cast<double*>(lammps_extract_global(e->lmp,"dt")));
 if(std::llround(lammps_get_natoms(e->lmp))!=e->n)throw std::runtime_error("particle count changed");
 return 0;}catch(const std::exception& e){error(err,cap,e.what());return 1;}
}
int read(void* obj,const char* port,viva_view* v,char* err,size_t cap){
 try{auto* e=(Engine*)obj;*v={};v->generation=e->tick;v->dtype=VIVA_F64;
 if(!std::strcmp(port,"md_time")){v->data=&e->tm;v->bytes=8;return 0;}
 if(!std::strcmp(port,"positions")){
  lammps_gather_atoms(e->lmp,"x",1,3,e->raw.data());check(e);
  for(int i=0;i<e->n;++i)for(int j=0;j<2;++j){double x=e->raw[3*i+j];e->pos[2*i+j]=x-8*std::floor(x/8);}
  v->rank=2;v->shape[0]=e->n;v->shape[1]=2;v->bytes=e->pos.size()*8;v->data=e->pos.data();return 0;
 }
 throw std::runtime_error("unknown port");}catch(const std::exception& e){error(err,cap,e.what());return 1;}
}
void close(void* obj){delete static_cast<Engine*>(obj);}
static const viva_module_v1 api={1,sizeof(viva_module_v1),"viva-lammps.catalyst",create,advance,read,bind,close};
extern "C" const viva_module_v1* viva_get_module_v1(){return &api;}
