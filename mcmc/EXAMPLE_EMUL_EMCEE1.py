"""Samples the LSST-Y1 cosmic shear posterior with emcee (emulated theory).

The likelihood is the LSST-Y1 cosmic-shear likelihood alone
(lsst_y1.cosmic_shear). The emul_cosmic_shear theory block (a
transformer network) predicts the 780 xi_+ and xi_- entries of its data
vector directly from the parameters listed in its `ord` option.

In these examples the cosmolike likelihood runs with use_emulator: 1:
it adds only the shear calibration, the point masses and the mask to the
emulated data vector (likelihood/_cosmolike_prototype_base.py). The
complete Cobaya configuration is the yaml_string below. Every chi2 in
this script is -2 (log prior + log likelihood), the -2 log posterior.

emcee is an ensemble sampler: a set of walkers (3 per sampled
parameter, or one per MPI process when there are more processes) moves
through parameter space, and each proposed move is built from the
positions of other walkers (differential-evolution moves, 80%, and
snooker moves, 20%). The walkers start at points drawn from the
reference distributions of the yaml. After the run, the first 5
autocorrelation times are discarded as burn-in and the chain is
thinned by half the shortest autocorrelation time.

Run from the Cocoa/ folder with Cocoa activated (start_cocoa.sh), under
MPI, for example (the project README lists the full commands):

    mpirun -n 5 python ./projects/lsst_y1/mcmc/EXAMPLE_EMUL_EMCEE1.py --maxfeval 1000000 \\
        --root ./projects/lsst_y1/ --outroot EXAMPLE_EMUL_EMCEE1

Options: --maxfeval = total likelihood evaluations, shared among the
walkers; --root = folder whose chains/ subfolder receives the output;
--outroot = output name; --progress = show emcee's progress bar.
Output in <root>chains/, in getdist's format: <outroot>.1.txt (weight,
log posterior, parameters, chi2*), <outroot>.ranges (prior bounds),
<outroot>.paramnames, <outroot>.covmat (the chain covariance), and the
emcee checkpoint <outroot>.h5.

Warning: the data-vector emulator was trained on CAMB takahashi halofit
vectors; the project's CAMB and EMUL2 examples and synthetic data use
mead2020, so chains are not comparable to them at accuracy-test precision.
"""
import warnings
import os
from sklearn.exceptions import InconsistentVersionWarning
# Silence warnings that are expected here, so the sampler output stays
# readable: a scikit-learn version mismatch when the pickled emulator
# models load, a deprecation message of the sacc package, numpy
# invalid-value and overflow warnings at points far from the emulator
# training range (their chi2 becomes 1e20 below), and known UserWarnings
# matched by their message text.
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
warnings.filterwarnings(
    "ignore",
    message=".*column is deprecated.*",
    module=r"sacc\.sacc",
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=r".*invalid value encountered*",
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=r".*overflow encountered*",
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*Function not smooth or differentiabl*",
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*Hartlap correction*",
)
import functools, iminuit, copy, argparse, random, time 
import emcee, itertools
import numpy as np
from emcee.autocorr import AutocorrError
from cobaya.yaml import yaml_load
from cobaya.model import get_model
from getdist import IniFile
from getdist import loadMCSamples
from schwimmbad import MPIPool
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser(prog='EXAMPLE_EMUL_EMCEE')

def parse_progress(value):
    choice = value.lower()
    if choice in ("true", "1"):
        return True
    if choice in ("false", "0"):
        return False
    raise argparse.ArgumentTypeError("--progress needs true or false")


parser.add_argument(
    "--maxfeval",
    dest="maxfeval",
    help="Minimizer: maximum number of likelihood evaluations",
    type=int,
    nargs='?',
    const=1,
    default=5000,
)
parser.add_argument(
    "--root",
    dest="root",
    help="Name of the Output File",
    nargs='?',
    const=1,
    default="./projects/lsst_y1/",
)
parser.add_argument(
    "--outroot",
    dest="outroot",
    help="Name of the Output File",
    nargs='?',
    const=1,
    default="test.dat",
)
parser.add_argument(
    "--progress",
    dest="progress",
    help="Show Emcee Progress",
    nargs='?',
    const=True,
    type=parse_progress,
    default=False,
)
# parse_known_args (unlike parse_args) ignores options it does not define,
# such as those an MPI launcher adds, instead of stopping
args, unknown = parser.parse_known_args()
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# yaml_string = the complete Cobaya configuration: likelihoods, sampled and
# derived parameters with their priors, and the emulator theory blocks
# (file = the trained network, extra = its normalization data, ord = the
# order of the network inputs, extrapar = the network architecture). The
# lines starting with # inside the string are YAML comments.
yaml_string=r"""
likelihood:
  lsst_y1.cosmic_shear:
    # every option not listed here takes the value of likelihood/cosmic_shear.yaml (see its comments)
    # path: the folder with this project's data (the .dataset file and the files it names)
    path: ./external_modules/data/lsst_y1

    # theory route and run options
    # use_emulator: theory route: 0 = Boltzmann code, 1 = data-vector emulators,
    # 2 = hybrid (emulated background and P(k), CosmoLike projections)
    use_emulator: 1

params:
  As_1e9:
    prior:
      min: 0.5
      max: 5
    ref:
      dist: norm
      loc: 2.1
      scale: 0.65
    proposal: 0.4
    latex: 10^9 A_\mathrm{s}
    drop: true
    renames: A
  ns:
    prior:
      min: 0.89
      max: 1.04
    ref:
      dist: norm
      loc: 0.96605
      scale: 0.01
    proposal: 0.01
    latex: n_\mathrm{s}
  H0:
    prior:
      min: 55
      max: 91
    ref:
      dist: norm
      loc: 67.32
      scale: 5
    proposal: 3
    latex: H_0
  omegab:
    prior:
      min: 0.03
      max: 0.07
    ref:
      dist: norm
      loc: 0.0495
      scale: 0.004
    proposal: 0.004
    latex: \Omega_\mathrm{b}
    drop: true
  omegam:
    prior:
      min: 0.2
      max: 0.47499999999999987
    ref:
      dist: norm
      loc: 0.316
      scale: 0.02
    proposal: 0.02
    latex: \Omega_\mathrm{m}
    drop: true
  mnu:
    value: 0.06
  omegabh2:
    value: 'lambda omegab, H0: omegab*(H0/100)**2'
    latex: \Omega_\mathrm{b} h^2
  omegach2:
    value: 'lambda omegam, omegab, mnu, H0: (omegam-omegab)*(H0/100)**2-(mnu*(3.046/3)**0.75)/94.0708'
    latex: \Omega_\mathrm{c} h^2
  logA:
    value: 'lambda As_1e9: np.log(10*As_1e9)'
  LSST_BARYON_Q1:
    value: 0.0
    latex: Q1_\mathrm{LSST}^1
  LSST_BARYON_Q2:
    value: 0.0
    latex: Q2_\mathrm{LSST}^2
  # WL photo-z errors
  LSST_DZ_S1:
    prior:
      dist: norm
      loc: 0.0414632
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0414632
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^1
  LSST_DZ_S2:
    prior:
      dist: norm
      loc: 0.00147332
      scale: 0.002
    ref:
      dist: norm
      loc: 0.00147332
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^2
  LSST_DZ_S3:
    prior:
      dist: norm
      loc: 0.0237035
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0237035
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^3
  LSST_DZ_S4:
    prior:
      dist: norm
      loc: -0.0773436
      scale: 0.002
    ref:
      dist: norm
      loc: -0.0773436
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^4
  LSST_DZ_S5:
    prior:
      dist: norm
      loc: -8.67127e-05
      scale: 0.002
    ref:
      dist: norm
      loc: -8.67127e-05
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^5
  # Intrinsic alignment
  LSST_A1_1:
    prior:
      min: -5
      max:  5
    ref:
      dist: norm
      loc: 0.7
      scale: 0.5
    proposal: 0.5
    latex: A_\mathrm{1-IA,LSST}^1
  LSST_A1_2:
    prior:
      min: -5
      max:  5
    ref:
      dist: norm
      loc: -1.7
      scale: 0.5
    proposal: 0.5
  # Shear calibration parameters
  LSST_M1:
    prior:
      dist: norm
      loc: 0.0191832
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0191832
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^1
  LSST_M2:
    prior:
      dist: norm
      loc: -0.0431752
      scale: 0.005
    ref:
      dist: norm
      loc: -0.0431752
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^2
  LSST_M3:
    prior:
      dist: norm
      loc: -0.034961
      scale: 0.005
    ref:
      dist: norm
      loc: -0.034961
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^3
  LSST_M4:
    prior:
      dist: norm
      loc: -0.0158096
      scale: 0.005
    ref:
      dist: norm
      loc: -0.0158096
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^4
  LSST_M5:
    prior:
      dist: norm
      loc: -0.0158096
      scale: 0.005
    ref:
      dist: norm
      loc: -0.0158096
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^5

theory:
  # emul_cosmic_shear: neural emulator of the cosmic-shear data vector (use_emulator: 1)
  emul_cosmic_shear:
    path: ./cobaya/cobaya/theories/
    stop_at_error: True
    extra_args:
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: 'cuda'
      file:  ['projects/lsst_y1/emulators/lcdm_nla_halofit_cosmic_shear_trf/transformer.emul']
      extra: ['projects/lsst_y1/emulators/lcdm_nla_halofit_cosmic_shear_trf/transformer.h5']
      ord:   [['logA','ns','H0','omegabh2','omegach2',
               'LSST_DZ_S1','LSST_DZ_S2','LSST_DZ_S3','LSST_DZ_S4','LSST_DZ_S5',
               'LSST_A1_1','LSST_A1_2']]
      extrapar: [{'MLA': 'TRF', 'INT_DIM_RES': 256,
                  'INT_DIM_TRF': 1024, 'NC_TRF': 32, 'OUTPUT_DIM': 780}]
"""
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# model = the Cobaya model of the configuration: model.logprior,
# model.loglike and model.logposterior evaluate one point
model = get_model(yaml_load(yaml_string))
def chi2(p):
    """Return -2 (log prior + log likelihood) at one parameter point.

    Arguments:
      p = sampled-parameter values in Cobaya's sampled order (a list or array), or a {name:
          value} dictionary.

    Returns:
      float; 1e20 when the prior or the likelihood is infinite or NaN
      (outside the prior, or an evaluation that failed), so samplers and
      minimizers treat the point as forbidden.

    Raises:
      ValueError when a parameter value is infinite or NaN.
    """
    p = [float(v) for v in p.values()] if isinstance(p, dict) else p
    if np.any(np.isinf(p)) or  np.any(np.isnan(p)):
      raise ValueError(f"At least one parameter value was infinite (CoCoa) param = {p}")
    point = dict(zip(model.parameterization.sampled_params(), p))
    res1 = model.logprior(point, make_finite=False)
    if np.isinf(res1) or  np.any(np.isnan(res1)):
      return 1.e20
    res2 = model.loglike(
        point,
        make_finite=False,
        cached=False,
        return_derived=False,
    )
    if np.isinf(res2) or  np.any(np.isnan(res2)):
      return 1e20
    return -2.0*(res1+res2)
def chi2v2(p):
    """Return the -2 log posterior split into its parts at one point.

    Arguments:
      p = sampled-parameter values, as in chi2.

    Returns:
      1D array: -2 log likelihood of each likelihood of the model, in the
      order of the yaml likelihood block, followed by -2 log prior.
    """
    p = [float(v) for v in p.values()] if isinstance(p, dict) else p
    point = dict(zip(model.parameterization.sampled_params(), p))
    logposterior = model.logposterior(point, as_dict=True)
    chi2likes=-2*np.array(list(logposterior["loglikes"].values()))
    chi2prior=-2*np.atleast_1d(model.logprior(point,make_finite=False))
    return np.concatenate((chi2likes, chi2prior))
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
def chain(
    x0,  # initial walker positions [nwalkers, ndim]
    ndim,  # number of sampled parameters
    nwalkers,  # number of ensemble walkers
    cov,  # parameter covariance, unused by these emcee moves
    names,  # sampled parameter names
    maxfeval=3000,  # number of steps per walker
    pool=None,  # MPI pool for walker evaluations, or None
    checkpoint=None,  # HDF5 chain filename
):
    """Run emcee and return the thinned, burned-in chain.

    Arguments:
      x0         = starting points [nwalkers, ndim].
      ndim       = number of sampled parameters.
      nwalkers   = number of walkers.
      cov        = parameter covariance (not used by the moves here).
      names      = sampled-parameter names.
      maxfeval   = steps per walker.
      pool       = MPI pool that evaluates the walkers, or None.
      checkpoint = HDF5 file where emcee stores the chain as it runs.

    Returns:
      [rows, tau]: rows [n, ndim + 3] = weight 1, log posterior, the
      parameters and chi2 = -2 log posterior; tau = the integrated
      autocorrelation time of each parameter, in steps.
    """

    def logprob(
        params,  # sampled parameter vector of one walker
        *args,  # additional callback arguments, unused here
    ):
        """Return the log probability -chi2/2 emcee samples (-inf if forbidden)."""
        res = chi2(params)
        if (1.e19 < res or np.isinf(res) or  np.isnan(res)):
          return -np.inf
        else:
          return -0.5*res

    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    backend = emcee.backends.HDFBackend(checkpoint)
    
    sampler = emcee.EnsembleSampler(
        nwalkers=nwalkers,
        ndim=ndim,
        log_prob_fn=logprob,
        parameter_names=names,
        moves=[
            (emcee.moves.DEMove(), 0.8),
            (emcee.moves.DESnookerMove(), 0.2),
        ],
        pool=pool,
        backend=backend,
    )
    sampler.run_mcmc(
        x0,
        maxfeval,
        skip_initial_state_check=True,
        progress=args.progress,
    )
    
    tau = sampler.get_autocorr_time(quiet=True, has_walkers=True)
    print(f"Partial Result: tau = {tau}, nwalkers={nwalkers}")

    if not np.all(np.isfinite(tau)) or np.any(tau <= 0):
        raise ValueError("autocorrelation times must be finite and positive")
    burn_in = int(5*np.max(tau))
    thin = max(1, int(0.5*np.min(tau)))
    xf      = sampler.get_chain(
        flat=True,
        discard=burn_in,
        thin=thin,
    )
    lnpf    = sampler.get_log_prob(
        flat=True,
        discard=burn_in,
        thin=thin,
    )
    weights = np.ones((len(xf),1), dtype='float64')
    local_chi2 = -2*lnpf
    
    return [np.concatenate([
        weights,
        (-lnpf)[:,None],
        xf,
        local_chi2[:,None],
    ], axis=1),
            tau]

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# The block below runs only when this file is executed as a script.
# MPIPool (schwimmbad) makes MPI rank 0 the master, which runs the block;
# every other rank waits in pool.wait(), evaluating the walkers the master
# sends, until the master closes the pool, and then exits.
if '__main__' == __name__:
    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)
        
        # dim = number of sampled parameters; bounds = the 99.9999% prior
        # ranges; nwalkers = 3 per parameter, at least one per MPI process;
        # maxevals = steps per walker
        dim      = model.prior.d()                                      # Cobaya call
        bounds   = model.prior.bounds(confidence=0.999999)              # Cobaya call
        names    = list(model.parameterization.sampled_params().keys()) # Cobaya Call
        nwalkers = max(3*dim,pool.comm.Get_size())
        maxevals = int(args.maxfeval/(nwalkers))
        print(
            f"\n\n\n"
            f"maxfeval={args.maxfeval}, "
            f"nwalkers={nwalkers}, "
            f"maxfeval per walker = {maxevals}"
            f"\n\n\n",
        )
        # get initial points: one draw per walker from the yaml ref -----------
        x0 = [] # Initial point x0
        for j in range(nwalkers):
          (tmp_x0, tmp) = model.get_valid_point(
              max_tries=10000,
              ignore_fixed_ref=False,
              logposterior_as_dict=True,
          )
          x0.append(tmp_x0[0:dim])
        x0 = np.array(x0, dtype='float64')
        
        # get the covariance of the prior -------------------------------------
        cov = model.prior.covmat(ignore_external=False) # cov from prior
        
        # the emcee checkpoint: an HDF5 file that stores the chain as it runs
        checkpoint = f"{args.root}chains/{args.outroot}.h5"
      
        #emcee.backends.HDFBackend(filename)
        # run the chains (chain() returns [rows, autocorrelation times]) ------
        res = chain(
            x0=np.array(x0, dtype='float64'),
            ndim=dim,
            nwalkers=nwalkers,
            cov=cov,
            names=names,
            maxfeval=maxevals,
            pool=pool,
            checkpoint=checkpoint,
        )

        # save the chain in getdist's text format: <outroot>.1.txt -----------
        os.makedirs(os.path.dirname(f"{args.root}chains/"),exist_ok=True)
        hd=f"nwalkers={nwalkers}, maxfeval={args.maxfeval}, max tau={res[1]}\n"
        np.savetxt(
            f"{args.root}chains/{args.outroot}.1.txt",
            res[0],
            fmt="%.7e",
            header=hd + ' '.join(names),
            comments="# ",
        )
        # save the .ranges file (prior bounds, read by getdist) --------------
        hd = ["weights","lnp"] + names + ["chi2*"]
        rows = [(
            str(n),
            float(l),
            float(h),
        ) for (
            n,
            l,
            h,
        ) in zip(
            names,
            bounds[:,0],
            bounds[:,1],
        )]
        with open(f"{args.root}chains/{args.outroot}.ranges", "w") as f: 
          f.write(f"# {' '.join(hd)}\n")
          f.writelines(f"{n} {l:.5e} {h:.5e}\n" for (
              n,
              l,
              h,
          ) in rows)

        # save the .paramnames file (name and LaTeX label per column) --------
        param_info = model.info()['params']
        latex  = [param_info[x]['latex'] for x in names]
        names.append("chi2*")
        latex.append("\\chi^2")
        np.savetxt(
            f"{args.root}chains/{args.outroot}.paramnames",
            np.column_stack((names,latex)),
            fmt="%s",
        )
    
        # save the chain covariance (.covmat), read back with getdist --------
        samples = loadMCSamples(
            f"{args.root}chains/{args.outroot}",
            settings={'ignore_rows': u'0.0'},
        )
        np.savetxt(
            f"{args.root}chains/{args.outroot}.covmat",
            np.array(samples.cov(), dtype='float64'),
            fmt="%.5e",
            header=' '.join(names),
            comments="# ",
        )
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------