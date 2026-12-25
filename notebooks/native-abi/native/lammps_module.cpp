#include "viva_module.h"
#include <lammps/library.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <memory>
#include <vector>
struct Engine {
  void *lmp=nullptr; uint64_t tick=0; int reactions=0;int64_t initial_atoms=0;
  int64_t counts[5]={}; double thermo[2]={}; std::vector<double> positions;
  ~Engine(){if(lmp) lammps_close(lmp);}
};
static void msg(char *e,size_t n,const char *s){if(n)std::snprintf(e,n,"%s",s);}
static void check(Engine *e){if(lammps_has_error(e->lmp)){char b[2048];lammps_get_last_error_message(e->lmp,b,sizeof b);throw std::runtime_error(b);}}
static int64_t rxn(Engine *e,int index){
  if(index>=e->reactions)return 0;
  auto *p=static_cast<double*>(lammps_extract_fix(e->lmp,"reaction",LMP_STYLE_GLOBAL,LMP_TYPE_VECTOR,index,0));check(e);
  if(!p)throw std::runtime_error("missing reaction counter"); int64_t result=std::llround(*p);lammps_free(p);return result;
}
static void snapshot(Engine *e){
  e->counts[0]=std::llround(lammps_get_natoms(e->lmp));e->counts[1]=std::llround(lammps_get_thermo(e->lmp,"bonds"));
  e->counts[2]=rxn(e,0);e->counts[3]=rxn(e,1);e->counts[4]=e->tick;
  e->thermo[0]=lammps_get_thermo(e->lmp,"temp"); e->thermo[1]=lammps_get_thermo(e->lmp,"pe")+lammps_get_thermo(e->lmp,"ke");check(e);
}
static void *create(const char *config,char *err,size_t n){
  try{auto e=std::make_unique<Engine>();char a0[]="viva-lammps",a1[]="-log",a2[]="none",a3[]="-screen",a4[]="none",a5[]="-nocite";
    char *argv[]={a0,a1,a2,a3,a4,a5};e->lmp=lammps_open_no_mpi(6,argv,nullptr);if(!e->lmp)throw std::runtime_error("LAMMPS initialization failed");
    lammps_file(e->lmp,config);check(e.get());
    if(lammps_has_id(e->lmp,"fix","reaction")){
        auto *size=static_cast<int*>(lammps_extract_fix(e->lmp,"reaction",LMP_STYLE_GLOBAL,LMP_SIZE_VECTOR,0,0));check(e.get());if(!size)throw std::runtime_error("no vector size");e->reactions=*size;
    }
    snapshot(e.get());e->initial_atoms=e->counts[0];return e.release();
  }catch(const std::exception &e){msg(err,n,e.what());return nullptr;}
}
static int advance(void *opaque,uint64_t begin,uint64_t end,char*err,size_t n){
  try{auto *e=static_cast<Engine*>(opaque);if(e->tick!=begin||end<=begin)throw std::runtime_error("noncontiguous advance");
    std::string cmd="run "+std::to_string(end-begin)+" pre no post no";lammps_command(e->lmp,cmd.c_str());check(e);e->tick=end;snapshot(e);if(e->counts[0]!=e->initial_atoms||e->counts[1]!=e->counts[2]-e->counts[3]||!std::isfinite(e->thermo[0])||!std::isfinite(e->thermo[1]))throw std::runtime_error("native particle or event ledger violated");return 0;
  }catch(const std::exception &e){msg(err,n,e.what());return 1;}
}
static int read(void *opaque,const char *port,viva_view *v,char*err,size_t n){
 try{
  auto *e=static_cast<Engine*>(opaque);*v={};v->rank=0;v->generation=e->tick;v->bytes=8;
  const char *count_names[]={"atoms","bonds","formed","broken","ticks"};const char *thermo_names[]={"temperature","energy"};
  for(int i=0;i<5;++i)if(!std::strcmp(port,count_names[i])){v->dtype=VIVA_I64;v->data=&e->counts[i];return 0;}
  for(int i=0;i<2;++i)if(!std::strcmp(port,thermo_names[i])){v->dtype=VIVA_F64;v->data=&e->thermo[i];return 0;}
  if(!std::strcmp(port,"positions")){
      e->positions.resize(e->counts[0]*3);
      lammps_gather_atoms(e->lmp,"x",1,3,e->positions.data());check(e);
      v->dtype=VIVA_F64;v->rank=2;v->shape[0]=e->counts[0];v->shape[1]=3;v->bytes=e->positions.size()*8;v->data=e->positions.data();return 0;
  }
  throw std::runtime_error("unknown LAMMPS port");
 }catch(const std::exception &e){msg(err,n,e.what());return 1;}
}
static int bind(void *,const char*,const viva_view*,char*err,size_t n){msg(err,n,"read-only simulator in this pilot");return 1;}
static void close(void *opaque){delete static_cast<Engine*>(opaque);}
static const viva_module_v1 api={1,sizeof(viva_module_v1),"viva-lammps.native",create,advance,read,bind,close};
extern "C" const viva_module_v1 *viva_get_module_v1(){return &api;}
