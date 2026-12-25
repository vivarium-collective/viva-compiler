// Independently loadable native Step-equivalent module.
#include "viva_module.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <new>
struct Ledger{
    int64_t counts[5]={},initial_atoms=0,formed=0,broken=0;
    uint64_t generation[5]={},tick=0; int64_t checks=0; unsigned bound=0;
    double fraction=0;
};
static void msg(char*e,size_t n,const char*s){if(n)std::snprintf(e,n,"%s",s);}
static void *create(const char*,char*,size_t){return new(std::nothrow) Ledger;}
static int bind(void*o,const char*port,const viva_view*v,char*e,size_t n){
    if(v->dtype!=VIVA_I64||v->rank!=0||v->bytes!=sizeof(int64_t)||!v->data){msg(e,n,"count interface mismatch");return 1;}
    auto*l=static_cast<Ledger*>(o);const char *names[]={"atoms","bonds","formed","broken","ticks"};
    for(int i=0;i<5;++i)if(!std::strcmp(port,names[i])){std::memcpy(&l->counts[i],v->data,8);l->generation[i]=v->generation;l->bound|=1u<<i;return 0;}
    msg(e,n,"unknown count port");return 1;
}
static int advance(void*o,uint64_t begin,uint64_t end,char*e,size_t n){
    auto*l=static_cast<Ledger*>(o);auto*a=l->counts;
    if(l->bound!=31||l->tick!=begin||end<=begin||a[4]!=int64_t(end)||l->generation[0]!=end||l->generation[1]!=end||l->generation[2]!=end||l->generation[3]!=end||l->generation[4]!=end){msg(e,n,"stale input or time mismatch");return 1;}
    if(!l->initial_atoms)l->initial_atoms=a[0];
    if(a[0]<=0||a[0]!=l->initial_atoms||a[1]<0||2*a[1]>a[0]||a[1]!=a[2]-a[3]||a[2]<l->formed||a[3]<l->broken){std::snprintf(e,n,"conservation or event ledger violated: atoms=%lld bonds=%lld formed=%lld broken=%lld ticks=%lld",(long long)a[0],(long long)a[1],(long long)a[2],(long long)a[3],(long long)a[4]);return 1;}
    l->formed=a[2];l->broken=a[3];l->tick=end;l->bound=0;l->checks+=3;l->fraction=2.0*a[1]/a[0];return 0;
}
static int read(void*o,const char*port,viva_view*v,char*e,size_t n){
   auto*l=static_cast<Ledger*>(o);*v={};v->rank=0;v->generation=l->tick;v->bytes=8;
   if(!std::strcmp(port,"bound_fraction")){v->dtype=VIVA_F64;v->data=&l->fraction;}
   else if(!std::strcmp(port,"checks")){v->dtype=VIVA_I64;v->data=&l->checks;}
   else{msg(e,n,"unknown ledger port");return 1;}return 0;
}
static void close(void*o){delete static_cast<Ledger*>(o);}
static const viva_module_v1 api={1,sizeof(viva_module_v1),"viva-reaction-ledger.native",create,advance,read,bind,close};
extern "C" const viva_module_v1 *viva_get_module_v1(){return &api;}
