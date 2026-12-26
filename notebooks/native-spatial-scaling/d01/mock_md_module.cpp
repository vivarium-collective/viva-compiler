// D01.1 stand-in for the LAMMPS MD provider: FROZEN deterministic positions.
//
// The real viva-lammps native provider links libLAMMPS (-llammps), so the MD
// role needs Linux. For the D01.1 macOS/CI parity gate we replace it with this
// self-contained provider that holds the initial positions/types fixed and
// advances only the clock. It is fully deterministic, so the native host and
// the Python Composite executor present byte-identical positions -- which is
// exactly what the parity gate needs. It exercises the real spatio-flux
// reaction/diffusion/sense kernels + the barrier schedule + conservation, with
// no MD dynamics (that is D01.2, behind a Linux LAMMPS leg).
//
// Manifest format (one whitespace-separated stream):
//   md <n> <x0> <y0> <t0> <x1> <y1> <t1> ...   (n particles)
#include "viva_module.h"
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <cstdio>
#include <cstring>
#include <memory>

struct M {
    std::string role;
    int n = 0;
    uint64_t tick = 0;
    int64_t itick = 0, count = 0;
    std::vector<double> pos;      // 2*n row-major (x,y)
    std::vector<int64_t> types;   // n
};

static void err(char *e, size_t cap, const char *s) { if (cap) std::snprintf(e, cap, "%s", s); }

static void *create(const char *cfg, char *msg, size_t cap) {
    try {
        auto m = std::make_unique<M>();
        std::ifstream f(cfg);
        f >> m->role >> m->n;
        if (!f || m->role != "md" || m->n < 1) throw std::runtime_error("invalid md manifest");
        m->pos.resize(size_t(m->n) * 2);
        m->types.resize(m->n);
        for (int i = 0; i < m->n; ++i) {
            f >> m->pos[2 * i] >> m->pos[2 * i + 1] >> m->types[i];
            if (m->types[i] != 1 && m->types[i] != 2) throw std::runtime_error("unknown md type");
        }
        if (!f) throw std::runtime_error("short md manifest");
        m->count = m->n;
        return m.release();
    } catch (const std::exception &e) { err(msg, cap, e.what()); return nullptr; }
}

// Frozen: positions never move; only the clock advances.
static int advance(void *o, uint64_t begin, uint64_t end, char *msg, size_t cap) {
    try {
        auto &m = *static_cast<M *>(o);
        if (begin != m.tick || end <= begin || end > uint64_t(INT64_MAX))
            throw std::runtime_error("noncontiguous md advance");
        m.tick = end; m.itick = int64_t(end);
        return 0;
    } catch (const std::exception &e) { err(msg, cap, e.what()); return 1; }
}

static void expose(viva_view *v, uint32_t dtype, const void *ptr, std::initializer_list<uint64_t> dims) {
    v->dtype = dtype; v->rank = dims.size(); v->data = ptr; v->bytes = 8;
    size_t i = 0; for (auto d : dims) { v->shape[i++] = d; v->bytes *= d; }
}

static int read(void *o, const char *port, viva_view *v, char *msg, size_t cap) {
    try {
        auto &m = *static_cast<M *>(o); std::string p = port; *v = {}; v->generation = m.tick;
        uint64_t n = m.n;
        if (p == "tick") expose(v, VIVA_I64, &m.itick, {});
        else if (p == "positions") expose(v, VIVA_F64, m.pos.data(), {n, 2});
        else if (p == "types") expose(v, VIVA_I64, m.types.data(), {n});
        else throw std::runtime_error("unknown md output");
        return 0;
    } catch (const std::exception &e) { err(msg, cap, e.what()); return 1; }
}

// Accept the sense feedback (control, shape (8,)) and ignore it: frozen MD.
static int bind(void *o, const char *port, const viva_view *v, char *msg, size_t cap) {
    try {
        std::string p = port;
        if (p != "control") throw std::runtime_error("invalid md port");
        if (v->dtype != VIVA_F64 || v->rank != 1 || v->shape[0] != 8) throw std::runtime_error("md control face mismatch");
        return 0;
    } catch (const std::exception &e) { err(msg, cap, e.what()); return 1; }
}

static void close_(void *o) { delete static_cast<M *>(o); }

static const viva_module_v1 api = {1, sizeof(viva_module_v1), "d01.mock-md.frozen",
                                   create, advance, read, bind, close_};
extern "C" const viva_module_v1 *viva_get_module_v1() { return &api; }
