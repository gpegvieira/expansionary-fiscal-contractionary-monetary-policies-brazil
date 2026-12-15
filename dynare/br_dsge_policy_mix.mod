/*
 * BR-DSGE-Mix: DSGE core engine (SDD 2.1.1.2)
 *
 *
 * Endogenous variables in lower case are LOGS (written with exp()), so the
 * first-order solution computed by Dynare is a log-linearization.
 * Calibration values are provisional; final values come from the estimation.
 */

@#ifndef ESTIMATION
  @#define ESTIMATION = 0   // 1 = Bayesian estimation (needs ../data/processed/br_dsge_observables.mat)
@#endif

// -----------------------------------------------------------------------------
// Variables
// -----------------------------------------------------------------------------
var
    // households (logs)
    c          (long_name='Aggregate consumption')
    co         (long_name='Consumption, optimizing households')
    crt        (long_name='Consumption, rule-of-thumb households')
    lam        (long_name='Marginal utility, optimizing households')
    n          (long_name='Hours worked')
    w          (long_name='Real wage')
    // firms and prices (logs)
    y          (long_name='Output (GDP)')
    mc         (long_name='Real marginal cost')
    infl       (long_name='Inflation (IPCA), quarterly')
    infl_star  (long_name='Optimal reset price')
    disp       (long_name='Price dispersion')
    x1         (long_name='Price setting, auxiliary 1')
    x2         (long_name='Price setting, auxiliary 2')
    // monetary policy (logs)
    r          (long_name='Selic, gross quarterly')
    // fiscal policy
    g          (long_name='Government spending (log)')
    tax        (long_name='Lump-sum taxes (log)')
    b          (long_name='Public debt, end of period (log)')
    sp_y       (long_name='Primary surplus / GDP')
    debt_y     (long_name='Debt / annual GDP')
    nfsp_y     (long_name='Nominal deficit (NFSP) / GDP')
    // exogenous processes
    a          (long_name='Technology (log)')
    z          (long_name='Preference (log)')
    // observables (demeaned, percent)
    dy_obs     (long_name='Obs.: GDP growth, q/q')
    pi_obs     (long_name='Obs.: IPCA inflation, q/q')
    i_obs      (long_name='Obs.: Selic, quarterly')
    nfsp_obs   (long_name='Obs.: NFSP / GDP')
    ;

varexo
    eps_a      (long_name='Technology shock')
    eps_z      (long_name='Preference shock')
    eps_nu     (long_name='Monetary policy shock')
    eps_g      (long_name='Government spending shock')
    eps_s      (long_name='Primary surplus shock')
    ;

parameters
    betta        (long_name='Discount factor')
    siggma       (long_name='Inverse elasticity of intertemporal substitution')
    varphi       (long_name='Inverse Frisch elasticity')
    omega        (long_name='Share of rule-of-thumb households')
    epsilon      (long_name='Elasticity of substitution between goods')
    theta        (long_name='Calvo probability of not resetting prices')
    iota         (long_name='Indexation to past inflation')
    pi_target    (long_name='Annual inflation target')
    rho_r        (long_name='Taylor rule: smoothing')
    phi_pi       (long_name='Taylor rule: inflation')
    phi_dy       (long_name='Taylor rule: output growth')
    gy           (long_name='Government spending / GDP')
    by           (long_name='Debt / annual GDP')
    rho_s        (long_name='Fiscal rule: smoothing of the surplus')
    gamma_b      (long_name='Fiscal rule: response to debt')
    rho_a        (long_name='AR(1) technology')
    rho_z        (long_name='AR(1) preference')
    rho_g        (long_name='AR(1) government spending')
    ;

// -----------------------------------------------------------------------------
// Calibration (quarterly) -- provisional
// -----------------------------------------------------------------------------
betta     = 0.988;
siggma    = 1;
varphi    = 1;
omega     = 0.4;
epsilon   = 6;
theta     = 0.75;
iota      = 0.5;
pi_target = 0.045;
rho_r     = 0.8;
phi_pi    = 1.5;
phi_dy    = 0.25;
gy        = 0.20;
by        = 0.75;
rho_s     = 0.7;
gamma_b   = 0.3;
rho_a     = 0.9;
rho_z     = 0.5;
rho_g     = 0.9;

// -----------------------------------------------------------------------------
// Model
// -----------------------------------------------------------------------------
model;
    // steady-state values (functions of the parameters)
    # infl_ss = log(1 + pi_target) / 4;
    # r_ss    = infl_ss - log(betta);
    # mc_ss   = log((epsilon - 1) / epsilon);
    # sp_ss   = (exp(r_ss - infl_ss) - 1) * 4 * by;
    # crt_n   = exp(mc_ss) - gy - sp_ss;
    # co_n    = ((1 - gy) - omega * crt_n) / (1 - omega);
    # n_ss    = (mc_ss - siggma * log(co_n)) / (varphi + siggma);
    # g_ss    = log(gy) + n_ss;
    # nfsp_ss = 4 * by * (1 - exp(-infl_ss));
    # infl_ind      = iota * infl(-1) + (1 - iota) * infl_ss;   // indexation at t
    # infl_ind_lead = iota * infl     + (1 - iota) * infl_ss;   // indexation at t+1

    // ---- optimizing households
    [name='Marginal utility']
    lam = z - siggma * co;
    [name='Euler equation']
    lam = log(betta) + r + lam(+1) - infl(+1);
    [name='Labor supply (wage set by optimizing households)']
    w = varphi * n + siggma * co;

    // ---- rule-of-thumb households: spend labor income net of taxes
    [name='Rule-of-thumb consumption']
    exp(crt) = exp(w + n) - exp(tax);
    [name='Aggregate consumption']
    exp(c) = (1 - omega) * exp(co) + omega * exp(crt);

    // ---- firms (Calvo with indexation)
    [name='Production']
    y = a + n - disp;
    [name='Marginal cost']
    mc = w - a;
    [name='Price level']
    1 = theta * exp((epsilon - 1) * (infl - infl_ind)) + (1 - theta) * exp((1 - epsilon) * infl_star);
    [name='Price dispersion']
    exp(disp) = (1 - theta) * exp(-epsilon * infl_star) + theta * exp(epsilon * (infl - infl_ind) + disp(-1));
    [name='Optimal price']
    infl_star = log(epsilon / (epsilon - 1)) + x1 - x2;
    [name='Price setting recursion 1']
    exp(x1) = exp(lam + y + mc) + betta * theta * exp(epsilon * (infl(+1) - infl_ind_lead) + x1(+1));
    [name='Price setting recursion 2']
    exp(x2) = exp(lam + y) + betta * theta * exp((epsilon - 1) * (infl(+1) - infl_ind_lead) + x2(+1));

    // ---- market clearing
    [name='Goods market']
    exp(y) = exp(c) + exp(g);

    // ---- monetary policy
    [name='Taylor rule']
    r - r_ss = rho_r * (r(-1) - r_ss)
             + (1 - rho_r) * (phi_pi * (infl - infl_ss) + phi_dy * (y - y(-1))) + eps_nu;

    // ---- fiscal policy
    [name='Government spending']
    g = (1 - rho_g) * g_ss + rho_g * g(-1) + eps_g;
    [name='Primary surplus target (responds to debt)']
    sp_y = sp_ss + rho_s * (sp_y(-1) - sp_ss) + (1 - rho_s) * gamma_b * (debt_y - by) + eps_s;
    [name='Taxes']
    exp(tax) = sp_y * exp(y) + exp(g);
    [name='Government budget constraint']
    exp(b) = exp(r(-1) + b(-1) - infl) - sp_y * exp(y);
    [name='Debt / annual GDP']
    debt_y = exp(b - y) / 4;
    [name='Nominal deficit / GDP']
    nfsp_y = (exp(b) - exp(b(-1) - infl)) / exp(y);

    // ---- shocks
    [name='Technology']
    a = rho_a * a(-1) + eps_a;
    [name='Preference']
    z = rho_z * z(-1) + eps_z;

    // ---- measurement equations
    [name='Obs.: GDP growth']
    dy_obs = 100 * (y - y(-1));
    [name='Obs.: inflation']
    pi_obs = 100 * (infl - infl_ss);
    [name='Obs.: Selic']
    i_obs = 100 * (r - r_ss);
    [name='Obs.: NFSP']
    nfsp_obs = 100 * (nfsp_y - nfsp_ss);
end;

// -----------------------------------------------------------------------------
// Steady state (analytical)
// -----------------------------------------------------------------------------
steady_state_model;
    a = 0; z = 0;
    infl      = log(1 + pi_target) / 4;
    r         = infl - log(betta);
    infl_star = 0;
    disp      = 0;
    mc        = log((epsilon - 1) / epsilon);
    w         = mc;
    sp_y      = (exp(r - infl) - 1) * 4 * by;
    crt_ratio     = exp(mc) - gy - sp_y;                       // C_rt / N
    co_ratio      = ((1 - gy) - omega * crt_ratio) / (1 - omega);  // C_o / N
    n         = (mc - siggma * log(co_ratio)) / (varphi + siggma);
    y         = n;
    co        = log(co_ratio) + n;
    crt       = log(crt_ratio) + n;
    c         = log(1 - gy) + n;
    g         = log(gy) + n;
    tax       = log(gy + sp_y) + n;
    lam       = -siggma * co;
    x1        = lam + y + mc - log(1 - betta * theta);
    x2        = lam + y - log(1 - betta * theta);
    b         = log(4 * by) + y;
    debt_y    = by;
    nfsp_y    = 4 * by * (1 - exp(-infl));
    dy_obs = 0; pi_obs = 0; i_obs = 0; nfsp_obs = 0;
end;

shocks;
    var eps_a;  stderr 0.01;
    var eps_z;  stderr 0.01;
    var eps_nu; stderr 0.0025;
    var eps_g;  stderr 0.01;
    var eps_s;  stderr 0.005;
end;

// -----------------------------------------------------------------------------
// Steady state (FR-04) and Blanchard-Kahn (FR-05)
// -----------------------------------------------------------------------------
resid;
steady(tolf=1e-10);
check;

@#if ESTIMATION == 1
// -----------------------------------------------------------------------------
// Bayesian estimation: Kalman filter likelihood (FR-06) + RWMH (FR-07)
// -----------------------------------------------------------------------------
set_dynare_seed(20080101);
varobs dy_obs pi_obs i_obs nfsp_obs;

estimated_params;
    theta,   beta_pdf,   0.75, 0.10;
    iota,    beta_pdf,   0.50, 0.15;
    omega,   beta_pdf,   0.40, 0.10;
    rho_r,   beta_pdf,   0.75, 0.10;
    phi_pi,  normal_pdf, 1.50, 0.25;
    phi_dy,  normal_pdf, 0.25, 0.10;
    rho_s,   beta_pdf,   0.70, 0.10;
    gamma_b, gamma_pdf,  0.30, 0.10;
    rho_a,   beta_pdf,   0.50, 0.20;
    rho_z,   beta_pdf,   0.50, 0.20;
    rho_g,   beta_pdf,   0.50, 0.20;
    stderr eps_a,  inv_gamma_pdf, 0.01,   2;
    stderr eps_z,  inv_gamma_pdf, 0.01,   2;
    stderr eps_nu, inv_gamma_pdf, 0.0025, 2;
    stderr eps_g,  inv_gamma_pdf, 0.01,   2;
    stderr eps_s,  inv_gamma_pdf, 0.005,  2;
end;

estimation(datafile='../data/processed/br_dsge_observables.mat',
           mode_compute=4, mh_replic=20000, mh_nblocks=2, mh_jscale=0.3,
           nograph) y infl r debt_y;
@#endif
