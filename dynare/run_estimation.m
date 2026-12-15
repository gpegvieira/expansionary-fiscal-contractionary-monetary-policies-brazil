function results = run_estimation(mode, param_overrides)
% RUN_ESTIMATION  Entry point of the DSGE core engine, called by Python via subprocess.
%
%   octave --no-gui --eval "run_estimation"                 % solve at the calibration
%   octave --no-gui --eval "run_estimation('solve')"        % same
%   octave --no-gui --eval "run_estimation('estimate')"     % Bayesian estimation (RWMH)
%   run_estimation('solve', struct('phi_pi', 2.0))          % solve with other parameters
%
%   Both modes write dynare/output/br_dsge_results.mat (read with scipy.io.loadmat).
%
%   What it does (SDD 2.1.1.2 and 4.1)
%     1. Runs br_dsge_policy_mix.mod with Dynare: steady state, automatic
%        (symbolic) first-order linearization, QZ decomposition.
%     2. Checks the steady state, ||F(y_ss, theta)||_inf < 1e-10       (FR-04)
%     3. Checks the Blanchard-Kahn conditions                           (FR-05)
%        A failure is written to the file (bk_ok = 0) instead of raising an
%        error, so the web app can explain it to the user               (NFR-04)
%     4. Rewrites Dynare's solution in the notation of SDD Algorithm 1:
%            s_t = T s_{t-1} + R eps_t,   y_t = Z s_t,   eps_t ~ N(0, Q),  H = 0
%        with ALL endogenous variables in declaration order (deviations from
%        the steady state)
%     5. If data/processed/br_dsge_observables.mat exists, evaluates the
%        log-likelihood with the Kalman filter                         (FR-06)
%     6. In 'estimate' mode, runs Random-Walk Metropolis-Hastings, solves the
%        model at the posterior mean and saves the posterior draws      (FR-07)
%
%   Fields of br_dsge_results.mat
%     mode                    'solve' or 'estimate'
%     T, R, Z, Q, H           state-space matrices
%     steady_state            steady state of all endogenous variables
%     endo_names, exo_names, obs_names   names of rows/columns of T, R, Z
%     param_names, params     parameter values used
%     ss_residual             max |F(y_ss, theta)|
%     bk_ok, bk_info          1/0 and Dynare code (0 ok, 3 explosive, 4 indeterminate)
%     loglik                  Kalman log-likelihood of the data (NaN if no data)
%     dr                      Dynare decision rules (ghx, ghu, order_var, ys)
%   only in 'estimate' mode:
%     posterior_draws         draws after burn-in (draws x estimated parameters)
%     posterior_names         names of the columns of posterior_draws
%     posterior_mean          posterior mean, same order
%     log_data_density        modified harmonic mean estimate
%     mh_acceptance_rate      acceptance rate of each chain
%     seed                    PRNG seed used (set in the .mod)

if nargin < 1 || isempty(mode)
    mode = 'solve';
end
if nargin < 2
    param_overrides = struct();
end
if ~any(strcmp(mode, {'solve', 'estimate'}))
    error('run_estimation:mode', 'mode must be ''solve'' or ''estimate''.');
end

global M_ oo_ options_ bayestopt_

% Work inside dynare/ whatever folder Python calls us from
here = fileparts(mfilename('fullpath'));
old_dir = pwd();
cd(here);
cleanup = onCleanup(@() cd(old_dir));

data_file = fullfile('..', 'data', 'processed', 'br_dsge_observables.mat');
out_file  = fullfile('output', 'br_dsge_results.mat');
obs_names = {'dy_obs'; 'pi_obs'; 'i_obs'; 'nfsp_obs'};

results = struct();
results.mode = mode;

% ---------------------------------------------------------------------------
% 1. Run the model (and the estimation)
% ---------------------------------------------------------------------------
if strcmp(mode, 'estimate')
    if ~exist(data_file, 'file')
        error('run_estimation:noData', 'Data file not found: %s', data_file);
    end
    dynare br_dsge_policy_mix noclearall nolog nograph -DESTIMATION=1

    % posterior draws (all chains, after burn-in)
    files = dir(fullfile(M_.dname, 'metropolis', [M_.fname '_mh*_blck*.mat']));
    nblck = options_.mh_nblck;
    chains = cell(nblck, 1);
    for k = 1:numel(files)
        tok = regexp(files(k).name, '_mh(\d+)_blck(\d+)\.mat$', 'tokens', 'once');
        b = str2double(tok{2});
        f = load(fullfile(files(k).folder, files(k).name), 'x2');
        chains{b} = [chains{b}; f.x2];
    end
    draws = [];
    for b = 1:nblck
        n_drop = floor(options_.mh_drop * size(chains{b}, 1));
        draws = [draws; chains{b}(n_drop + 1:end, :)];
    end
    results.posterior_draws    = draws;
    results.posterior_names    = bayestopt_.name;
    results.posterior_mean     = mean(draws, 1)';
    results.log_data_density   = oo_.MarginalDensity.ModifiedHarmonicMean;
    record = load_last_mh_history_file(fullfile(M_.dname, 'metropolis'), M_.fname);
    results.mh_acceptance_rate = record.AcceptanceRatio(:);
    results.seed               = 20080101;

    % solve the model at the posterior mean
    pm = oo_.posterior_mean;
    pnames = fieldnames(pm.parameters);
    for k = 1:numel(pnames)
        M_.params(strcmp(pnames{k}, M_.param_names)) = pm.parameters.(pnames{k});
    end
    snames = fieldnames(pm.shocks_std);
    for k = 1:numel(snames)
        j = strcmp(snames{k}, M_.exo_names);
        M_.Sigma_e(j, j) = pm.shocks_std.(snames{k})^2;
    end
else
    dynare br_dsge_policy_mix noclearall nolog nograph
end

% parameter overrides (e.g. sliders of the citizen mode)
fn = fieldnames(param_overrides);
for k = 1:numel(fn)
    idx = find(strcmp(fn{k}, M_.param_names));
    if isempty(idx)
        error('run_estimation:unknownParameter', 'Unknown parameter: %s', fn{k});
    end
    M_.params(idx) = param_overrides.(fn{k});
end

% ---------------------------------------------------------------------------
% 2-3. Steady state and Blanchard-Kahn
% ---------------------------------------------------------------------------
options_.order   = 1;
options_.noprint = 1;
oo_.dr = set_state_space(oo_.dr, M_);
[ys, ~, ss_info] = evaluate_steady_state(oo_.steady_state, [oo_.exo_steady_state; oo_.exo_det_steady_state], ...
                                         M_, options_, true);
if ss_info(1) == 0
    res = evaluate_static_model(ys, oo_.exo_steady_state, M_.params, M_, options_);
    results.ss_residual = max(abs(res));
    oo_.steady_state = ys;
else
    results.ss_residual = Inf;
end

% check() first: under Octave, Dynare 6.0's resol() can crash on
% indeterminate models instead of returning the error code
[~, ~, info] = check(M_, options_, oo_);
dr = [];
if info(1) == 0
    [dr, info] = resol(0, M_, options_, oo_.dr, oo_.steady_state, ...
                       oo_.exo_steady_state, oo_.exo_det_steady_state);
end
results.bk_info = info(1);
results.bk_ok   = double(info(1) == 0);

% ---------------------------------------------------------------------------
% 4. State-space form
% ---------------------------------------------------------------------------
n    = M_.endo_nbr;
nexo = M_.exo_nbr;
nobs = numel(obs_names);
results.endo_names  = M_.endo_names;
results.exo_names   = M_.exo_names;
results.obs_names   = obs_names;
results.param_names = M_.param_names;
results.params      = M_.params;
results.Q           = M_.Sigma_e;
results.H           = zeros(nobs);

if results.bk_ok
    state_idx = dr.order_var(M_.nstatic + (1:M_.nspred));
    T = zeros(n, n);
    T(dr.order_var, state_idx) = dr.ghx;
    R = zeros(n, nexo);
    R(dr.order_var, :) = dr.ghu;
    Z = zeros(nobs, n);
    for k = 1:nobs
        Z(k, strcmp(obs_names{k}, M_.endo_names)) = 1;
    end
    results.T = T;
    results.R = R;
    results.Z = Z;
    results.steady_state = dr.ys;
    results.dr = struct('ghx', dr.ghx, 'ghu', dr.ghu, 'order_var', dr.order_var, 'ys', dr.ys);
else
    results.T = []; results.R = []; results.Z = [];
    results.steady_state = [];
    results.dr = struct();
end

% ---------------------------------------------------------------------------
% 5. Kalman filter log-likelihood
% ---------------------------------------------------------------------------
results.loglik = NaN;
if exist(data_file, 'file')
    if results.bk_ok
        d = load(data_file);
        cols = cell(1, nobs);
        for k = 1:nobs
            cols{k} = d.(obs_names{k})(:);
        end
        results.loglik = kalman_loglik(results.T, results.R, results.Z, ...
                                       results.Q, results.H, [cols{:}]);
    else
        results.loglik = -Inf;
    end
end

% ---------------------------------------------------------------------------
% Save
% ---------------------------------------------------------------------------
if ~exist('output', 'dir')
    mkdir('output');
end
save('-v7', out_file, '-struct', 'results');
fprintf('Results written to %s (mode %s, Blanchard-Kahn ok = %d, steady-state residual = %.1e)\n', ...
        fullfile(here, out_file), mode, results.bk_ok, results.ss_residual);
end


% ===========================================================================
function ll = kalman_loglik(T, R, Z, Q, H, Y)
% Exact Gaussian log-likelihood by the Kalman filter.
%   Y: periods x observables, NaN = missing. Starts from the unconditional
%   distribution of the state (Dynare's default, lik_init = 1).
RQR = R * Q * R';
P = RQR; A = T;                               % P = T P T' + RQR (doubling)
for iter = 1:200
    P_new = P + A * P * A'; A = A * A;
    if max(abs(P_new(:) - P(:))) < 1e-15 * max(1, max(abs(P_new(:)))), P = P_new; break; end
    P = P_new;
end
P = (P + P') / 2;
a = zeros(size(T, 1), 1);
ll = 0;
for t = 1:size(Y, 1)
    obs = ~isnan(Y(t, :));
    if any(obs)
        Zi = Z(obs, :);
        v  = Y(t, obs)' - Zi * a;             % forecast error
        F  = Zi * P * Zi' + H(obs, obs);      % its covariance
        F  = (F + F') / 2;
        [cF, notpd] = chol(F);
        if notpd, ll = -Inf; return; end
        w  = cF' \ v;
        ll = ll - 0.5 * (sum(obs) * log(2*pi) + 2 * sum(log(diag(cF))) + w' * w);
        K  = (P * Zi') / F;                   % Kalman gain
        a  = a + K * v;
        P  = P - K * Zi * P;
    end
    a = T * a;
    P = T * P * T' + RQR;
    P = (P + P') / 2;
end
end
