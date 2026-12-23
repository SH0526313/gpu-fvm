// fvmcfd — finite-volume CFD framework for AMD GPUs (HIP)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace fvmcfd {

// Boundary conditions. Only Outflow is a Dirichlet condition on pressure (p = 0);
// every other side is a zero-flux pressure condition (except Periodic).
enum BcKind : int {
    BC_WALL = 0,
    BC_SLIP = 1,
    BC_INFLOW = 2,
    BC_OUTFLOW = 3,
    BC_PERIODIC = 4,
    BC_EMPTY = 5
};

struct BcSide {
    int type = BC_WALL;
    double ux = 0.0, uy = 0.0, uz = 0.0;
};

struct Bc {
    BcSide xm, xp, ym, yp, zm, zp;
};

// Plain-old-data block handed to every kernel.
struct Params {
    int nx = 0, ny = 0, nz = 0;
    double hx = 0.0, hy = 0.0, hz = 0.0;
    double inv_hx = 0.0, inv_hy = 0.0, inv_hz = 0.0;
    double inv_hx2 = 0.0, inv_hy2 = 0.0, inv_hz2 = 0.0;
    double dt = 0.0, nu = 0.0;
    double fx = 0.0, fy = 0.0, fz = 0.0;
    Bc bc;
    int px = 0, py = 0, pz = 0;   // periodic flags for each direction
    int singular = 0;             // pressure Poisson has no Dirichlet side
};

struct Config {
    std::string case_name = "cavity";
    std::string init = "rest";
    std::string out_dir = "out/cavity";
    int nx = 64, ny = 64, nz = 1;
    double lx = 1.0, ly = 1.0, lz = 1.0;
    double re = 100.0;
    double u_ref = 1.0;
    double nu = -1.0;             // <= 0: derived from re = u_ref * ly / nu
    double dt = 0.0;              // 0: derived from stability bound * dt_safety
    double dt_safety = 0.8;
    double time_end = -1.0;
    long long steps = 1000;
    int write_every = 0;
    int vtk_final = 1;
    int print_every = 100;
    double pressure_tol = 1e-8;
    int pressure_max_iter = 2000;
    double convergence_tol = 0.0;
    int convergence_min_steps = 100;
    double body_force[3] = {0.0, 0.0, 0.0};
    bool body_force_set = false;
    double lid_u = 1.0;
    double u_max = 1.0;
    Bc bc;
    int device = -1;
    int verbose = 1;
};

struct StepStats {
    double time = 0.0;
    double ke = 0.0;
    double max_speed = 0.0;
    double max_div = 0.0;
    double rel_change = 0.0;
    int pcg_iters = 0;
    double pcg_rel_resid = 0.0;
    double step_ms = 0.0;
};

struct DeviceBuf {
    double* ptr = nullptr;
    size_t count = 0;

    DeviceBuf() = default;
    ~DeviceBuf();
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept;
    DeviceBuf& operator=(DeviceBuf&& o) noexcept;

    void alloc(size_t n);
    void release();
    void swap(DeviceBuf& o) noexcept;
};

Config default_config(const std::string& case_name);
Config load_config(const std::string& path);
void set_config_value(Config& c, const std::string& key, const std::string& value);
void finalize_config(Config& c);
Params make_params(const Config& c);

// ---------------------------------------------------------------------------
// Kernel launchers (implemented in hip_kernels.hip)
// ---------------------------------------------------------------------------
void launch_init_fields(const Params& P, int init_type, double u_ref, double u_max,
                        double* u, double* v, double* w, double* p);
void launch_momentum(const Params& P,
                     const double* u, const double* v, const double* w,
                     double* un, double* vn, double* wn);
void launch_apply_bc(const Params& P, double* u, double* v, double* w);
void launch_divergence_rhs(const Params& P,
                           const double* u, const double* v, const double* w,
                           double* rhs);
void launch_projection(const Params& P, double* u, double* v, double* w, const double* p);
void launch_poisson_diag(const Params& P, double* diag);
void launch_poisson_matvec(const Params& P, const double* p, double* out);

void launch_copy(const double* src, double* dst, size_t n);
void launch_zero(double* dst, size_t n);
void launch_axpy(double* y, const double* x, double alpha, size_t n);
void launch_sub(double* y, const double* a, const double* b, size_t n);
void launch_rminusq(double* r, const double* q, double alpha, size_t n);
void launch_precondition(double* z, const double* r, const double* invdiag, size_t n);
void launch_search(double* d, const double* z, double beta, size_t n);

double reduce_sum(const double* a, size_t n, double* scratch, double* out_dev);
double reduce_dot(const double* a, const double* b, size_t n, double* scratch, double* out_dev);
void reduce_dot2(const double* a, const double* b, const double* c, const double* d,
                 size_t n, double* scratch, double* out2_dev, double* host_out2);
void reduce_metrics(const Params& P, const double* u, const double* v, const double* w,
                    double* scratch, double* out3_dev, double* host_out3);
void reduce_velocity_change(const Params& P,
                            const double* un, const double* uold,
                            const double* vn, const double* vold,
                            const double* wn, const double* wold,
                            double* scratch, double* out2_dev, double* host_out2);
void launch_cell_fields(const Params& P,
                        const double* u, const double* v, const double* w, const double* p,
                        float* out4);
void launch_poisson_rhs_from_exact(const Params& P, const double* p, double* out); // A*p

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------
class Solver {
public:
    explicit Solver(const Config& cfg);
    ~Solver();
    void run();
    void run_selftest();

private:
    Config cfg_;
    Params P_;
    int device_ = 0;
    std::string device_name_;
    size_t nu_ = 0, nv_ = 0, nw_ = 0, nc_ = 0;

    DeviceBuf u_, un_, v_, vn_, w_, wn_, p_;
    DeviceBuf u_prev_, v_prev_, w_prev_;
    DeviceBuf rhs_, r_, z_, d_, q_, diag_;
    DeviceBuf scratch_, red_out_;

    void step_(StepStats& s, double dt);
    int solve_pcg_(const Params& P, const double* b, double* x, double* rel_resid_out);
    void sync_device();
    std::string timestamp() const;
    void write_vtk(const std::string& path, long long step, double time);
    void write_profiles();
};

} // namespace fvmcfd
