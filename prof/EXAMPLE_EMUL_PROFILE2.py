"""Profiles one parameter of the CMB + BAO + SN + LSST-Y1 shear posterior (emulated).

The likelihoods are Planck 2018 CMB (high-l TTTEEE, low-l TT and EE),
DESI DR2 BAO, DES-Y5 supernovae and LSST-Y1 cosmic shear. Emulators
replace every Boltzmann-code product: theta* (emultheta), the drag-epoch
sound horizon (emulrdrag), the CMB spectra (emulcmb), the BAO and SN
distances (emulbaosn) and the 780 xi_+ and xi_- entries of the
cosmic-shear data vector (emul_cosmic_shear).

In these examples the cosmolike likelihood runs with use_emulator: 1:
it adds only the shear calibration, the point masses and the mask to the
emulated data vector (likelihood/_cosmolike_prototype_base.py). The
complete Cobaya configuration is the yaml_string below. Every chi2 in
this script is -2 (log prior + log likelihood), the -2 log posterior.

A profile fixes one sampled parameter at each value of a grid and
minimizes -2 log posterior over the others (the annealed emcee search
of min/EXAMPLE_EMUL_MINIMIZE2.py). The grid spans the minimum value plus
or minus --factor standard deviations (from --cov, or from the prior
covariance, which caps the factor at 1), clipped to the prior bounds,
with the minimum itself as the central point; the scan runs from the
center outward, each point starting from its neighbor's minimum.

Run from the Cocoa/ folder with Cocoa activated (start_cocoa.sh), under
MPI, for example (the project README lists the full commands):

    mpirun -n 5 python ./projects/lsst_y1/prof/EXAMPLE_EMUL_PROFILE2.py --profile ns \\
        --numpts 20 --minfile ./projects/lsst_y1/chains/example_min2.txt

Options: --profile = name of a sampled parameter (default ns);
--numpts = grid size (an odd value is reduced by
one before the central point is added); --factor; --cov = chain
covariance file relative to --root; --minfile = a MINIMIZE output, else
the global minimum is computed first; --nstw; --root; --outroot.
Output: <root>chains/<outroot>.<parameter>.txt, one row per grid value:
the value, the minimum chi2, the parameters of that minimum, -2 log
likelihood of each likelihood and -2 log prior.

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
from cobaya.yaml import yaml_load
from cobaya.model import get_model
from getdist import IniFile
from schwimmbad import MPIPool
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser(prog='EXAMPLE_EMUL_PROFILE1')
parser.add_argument(
    "--nstw",
    dest="nstw",
    help="Number of likelihood evaluations (steps) per temperature per walker",
    type=int,
    nargs='?',
    const=1,
    default=200,
)
parser.add_argument(
    "--root",
    dest="root",
    help="Name of the Output File",
    nargs='?',
    const=1,
    default="./projects/example/",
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
    "--profile",
    metavar="NAME",
    default="ns",
    help="Name of the sampled parameter to profile (default: ns)",
)
parser.add_argument(
    "--factor",
    dest="factor",
    help="Factor that set the bounds (multiple of cov matrix)",
    type=float,
    nargs='?',
    const=1.0,
    default=3.0,
)
parser.add_argument(
    "--numpts",
    dest="numpts",
    help="Number of Points to Compute Minimum",
    type=int,
    nargs='?',
    const=1,
    default=20,
)
parser.add_argument(
    "--minfile",
    dest="minfile",
    help="Minimization Result",
    nargs='?',
    const=1,
)
parser.add_argument(
    "--cov",
    dest="cov",
    help="Chain Covariance Matrix",
    nargs='?',
    const=1,
    default=None,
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
  planck_2018_highl_plik.TTTEEE:
    path: ./external_modules/
    clik_file: plc_3.0/hi_l/plik/plik_rd12_HM_v22b_TTTEEE_33_396.clik
  planck_2018_lowl.TT:
    path: ./external_modules
  # choose only one low ell EE likelihood
  #planck_2018_lowl.EE:
  #  path: ./external_modules
  planck_2018_lowl.EE_sroll2: null
  #planck_2020_lollipop.lowlE:
  #  data_folder: planck/lollipop
  bao.desi_dr2.desi_bao_all:
    path: ./external_modules/data/
  sn.desy5:
    path: ./external_modules/data/sn_data
  lsst_y1.cosmic_shear:
    # every option not listed here takes the value of likelihood/cosmic_shear.yaml (see its comments)
    # path: the folder with this project's data (the .dataset file and the files it names)
    path: ./external_modules/data/lsst_y1

    # theory route and run options
    # use_emulator: theory route: 0 = Boltzmann code, 1 = data-vector emulators,
    # 2 = hybrid (emulated background and P(k), CosmoLike projections)
    use_emulator: 1
  # top hat on the derived Omega_m (sampled here through omegach2,
  # omegabh2 and theta): log-likelihood 0 at 0.2 <= omegam < 0.475 and
  # -inf outside, the box the omegam prior sets in the other examples
  omegam_cap:
    external: "lambda _self: 0.0 if 0.2 <= _self.provider.get_param('omegam') < 0.475 else -np.inf"
    requires: {omegam: null}

params:
  logA:
    prior:
      min: 1.61
      max: 3.91
    ref:
      dist: norm
      loc: 3.0448
      scale: 0.05
    proposal: 0.05
    latex: \log(10^{10} A_\mathrm{s})
  ns:
    prior:
      min: 0.92
      max: 1.04
    ref:
      dist: norm
      loc: 0.96605
      scale: 0.005
    proposal: 0.005
    latex: n_\mathrm{s}
  thetastar:
    prior:
      min: 1
      max: 1.2
    ref:
      dist: norm
      loc: 1.04109
      scale: 0.0004
    proposal: 0.0002
    latex: 100\theta_\mathrm{*}
    renames: theta
  omegabh2:
    prior:
      min: 0.01
      max: 0.04
    ref:
      dist: norm
      loc: 0.022383
      scale: 0.005
    proposal: 0.005
    latex: \Omega_\mathrm{b} h^2
  omegach2:
    prior:
      min: 0.06
      max: 0.2
    ref:
      dist: norm
      loc: 0.12011
      scale: 0.03
    proposal: 0.03
    latex: \Omega_\mathrm{c} h^2
  tau:
    prior:
      min: 0.04
      max: 0.1
    ref:
      dist: norm
      loc: 0.055
      scale: 0.006
    proposal: 0.003
    latex: \tau_\mathrm{reio}
  As:
    derived: 'lambda logA: 1e-10*np.exp(logA)'
    latex: A_\mathrm{s}
  A:
    derived: 'lambda As: 1e9*As'
    latex: 10^9 A_\mathrm{s}
  mnu:
    value: 0.06
  w0pwa:
    value: -1.0
    latex: w_{0,\mathrm{DE}}+w_{a,\mathrm{DE}}
    drop: true
  w:
    value: -1.0
    latex: w_{0,\mathrm{DE}}
  wa:
    value: 'lambda w0pwa, w: w0pwa - w'
    derived: false
    latex: w_{a,\mathrm{DE}}
  H0:
    derived: true
    latex: H_0
  omegamh2:
    derived: true
    value: 'lambda omegach2, omegabh2, mnu: omegach2+omegabh2+(mnu*(3.046/3)**0.75)/94.0708'
    latex: \Omega_\mathrm{m} h^2
  omegam:
    derived: true
    latex: \Omega_\mathrm{m}
  rdrag:
    derived: true
    latex: r_\mathrm{drag}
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
  # emultheta: Gaussian-process emulator that converts the sampled 100theta_* into H0
  emultheta:
    path: ./cobaya/cobaya/theories/
    provides: ['H0', 'omegam']
    extra_args:
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: "cpu"
      file: ['external_modules/data/emultrf/CMB_TRF/emul_lcdm_thetaH0_GP.joblib']
      extra: ['external_modules/data/emultrf/CMB_TRF/extra_lcdm_thetaH0.npy']
      ord: [['omegabh2','omegach2','thetastar']]
      extrapar: [{'MLA' : "GP"}]
  # emulrdrag: Gaussian-process emulator of the sound horizon at the drag epoch r_drag
  emulrdrag:
    path: ./cobaya/cobaya/theories/
    provides: ['rdrag']
    extra_args:
      file: ['external_modules/data/emultrf/BAO_SN_RES/emul_lcdm_rdrag_GP.joblib']
      extra: ['external_modules/data/emultrf/BAO_SN_RES/extra_lcdm_rdrag.npy']
      ord: [['omegabh2','omegach2']]
  # emulcmb: neural emulators of the CMB TT, TE and EE spectra
  emulcmb:
    path: ./cobaya/cobaya/theories/
    extra_args:
      # This version of the emul was not trained with CosmoRec
      # eval: which spectra the emulator returns, in the order TT, TE, EE, PHIPHI
      eval: [True, True, True, False]
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: "cuda"
      ord: [['omegabh2','omegach2','H0','tau','ns','logA','mnu','w','wa'],
            ['omegabh2','omegach2','H0','tau','ns','logA','mnu','w','wa'],
            ['omegabh2','omegach2','H0','tau','ns','logA','mnu','w','wa'],
            None]
      file: ['external_modules/data/emultrf/CMB_TRF/emul_lcdm_CMBTT_CNN.pt',
             'external_modules/data/emultrf/CMB_TRF/emul_lcdm_CMBTE_CNN.pt',
             'external_modules/data/emultrf/CMB_TRF/emul_lcdm_CMBEE_CNN.pt',
             None]
      extra: ['external_modules/data/emultrf/CMB_TRF/extra_lcdm_CMBTT_CNN.npy',
              'external_modules/data/emultrf/CMB_TRF/extra_lcdm_CMBTE_CNN.npy',
              'external_modules/data/emultrf/CMB_TRF/extra_lcdm_CMBEE_CNN.npy',
              None]
      extrapar: [{'ellmax' : 5000, 'MLA': 'CNN', 'INTDIM': 4, 'INTCNN': 5120},
                 {'ellmax' : 5000, 'MLA': 'CNN', 'INTDIM': 4, 'INTCNN': 5120},
                 {'ellmax' : 5000, 'MLA': 'CNN', 'INTDIM': 4, 'INTCNN': 5120},
                 None]
  # emulbaosn: neural emulators of the background expansion (distances and H(z))
  emulbaosn:
    path: ./cobaya/cobaya/theories/
    stop_at_error: True
    extra_args:
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: "cuda"
      file:  [None, 'external_modules/data/emultrf/BAO_SN_RES/w0wa/emul_w0wa_H.pt']
      extra: [None, 'external_modules/data/emultrf/BAO_SN_RES/w0wa/extra_w0wa_H.npy']
      ord: [None, ['omegam','H0','w','wa']]
      extrapar: [{'MLA': 'INT', 'ZMIN' : 0.0001, 'ZMAX' : 3, 'NZ' : 600},
                 {'MLA': 'ResMLP', 'offset' : 0.0, 'INTDIM' : 4, 'NLAYER' : 6,
                  'TMAT': 'external_modules/data/emultrf/BAO_SN_RES/w0wa/PCA_w0wa_H.npy',
                  'ZLIN': 'external_modules/data/emultrf/BAO_SN_RES/w0wa/z_lin_w0wa.npy'}]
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

# Use Cobaya's sampled order to locate this parameter in the optimizer vectors.
names = list(model.parameterization.sampled_params())
if args.profile not in names:
    sampled_names = ", ".join(names)
    parser.error(
        f"--profile {args.profile!r} must name a sampled parameter. "
        f"Choose from: {sampled_names}",
    )
profile_index = names.index(args.profile)

def chi2(p):
    """Return -2 (log prior + log likelihood) at one parameter point.

    Arguments:
      p = sampled-parameter values in Cobaya's sampled order (a list or array), or a
          {name: value} dictionary.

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
    res1 = model.logprior(point,make_finite=False)
    if np.isinf(res1) or  np.any(np.isnan(res1)):
      return 1e20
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
def min_chi2(
    x0,  # starting parameter vector in full sampled order
    cov,  # proposal covariance of the sampled parameters
    fixed=-1,  # index held at its initial value; -1 varies all parameters
    nstw=200,  # steps per temperature per walker
    nwalkers=5,  # number of ensemble walkers
    pool=None,  # MPI pool for walker evaluations, or None
):
    """Return the minimum of chi2 found by an annealed emcee search.

    Each temperature T of the ladder runs nwalkers walkers for nstw steps
    on log probability -chi2/(2T), starting from a Gaussian cloud of
    covariance cov x T/3 around the best point so far.

    Arguments:
      x0       = starting parameter vector (full sampled order).
      cov      = proposal covariance of the sampled parameters.
      fixed    = index of a parameter held at x0[fixed] (a profile), or -1 to vary
                 every parameter.
      nstw     = steps per temperature per walker.
      nwalkers = number of emcee walkers.
      pool     = MPI pool that evaluates the walkers, or None.

    Returns:
      the best parameter vector; with fixed > -1 it omits the fixed
      parameter. With a fixed parameter the ladder starts at T = 0.3.
    """

    def mychi2(
        params,  # free parameter values for one walker
        *args,  # fixed value, fixed index and annealing temperature
    ):
        """Return chi2/T, with the fixed parameter reinserted.

        args = (z, fixed, T): the value z of the fixed parameter, its index
        (-1 or below = none) and the temperature T.
        """
        (
            z,
            fixed,
            T,
        ) = args
        params = np.array(params, dtype='float64')
        if -1 < fixed:
            params = np.insert(
                params,
                fixed,
                z,
            )
        return chi2(p=params)/T
    if -1 < fixed:
        z      = x0[fixed]
        x0     = np.delete(x0, (fixed))
        args = (
            z,
            fixed,
            1.0,
        )
        cov = np.delete(
            cov,
            (fixed),
            axis=0,
        )
        cov = np.delete(
            cov,
            (fixed),
            axis=1,
        )
    else:
        args = (
            0.0,
            -2.0,
            1.0,
        )

    def logprob(
        params,  # free parameter values for one walker
        *args,  # fixed value, fixed index and annealing temperature
    ):
        """Return the log probability -chi2/2 emcee samples (-inf if forbidden)."""
        res = mychi2(params, *args)
        if (1.e19 < res or np.isinf(res) or  np.isnan(res)):
          return -np.inf
        else:
          return -0.5*res
    
    class GaussianStep:
       """Draws a Gaussian cloud of starting points around a vector.

       A class whose instances can be called like a function: the
       instance stores the covariance stepsize x cov, and calling it with
       a point x returns one draw from N(x, stepsize x cov), shape [1, n].
       """
       def __init__(self, stepsize=0.2):
           """Store the covariance stepsize x cov."""
           self.cov = stepsize*cov
       def __call__(self, x):
           """Return one Gaussian draw around x, shape [1, len(x)]."""
           return np.random.multivariate_normal(
               x,
               self.cov,
               size=1,
           )
    
    ndim        = int(x0.shape[0])
    nwalkers    = int(nwalkers)
    nstw        = int(nstw)
    if -1 == fixed:
      temperature = np.array([
          1.0,
          0.25,
          0.1,
          0.005,
          0.001,
      ], dtype='float64')
    else:
      temperature = np.array([
          0.3,
          0.1,
          0.005,
          0.001,
      ], dtype='float64')
    stepsz      = temperature/3.0

    partial_samples = [x0]
    partial = [mychi2(x0, *args)]

    for i in range(len(temperature)):
        x = [] # Initial point
        for j in range(nwalkers):
            x.append(GaussianStep(stepsize=stepsz[i])(x0)[0,:]) 
        sampler = emcee.EnsembleSampler(
            nwalkers=nwalkers,
            ndim=ndim,
            log_prob_fn=logprob,
            args=(
                args[0],
                args[1],
                temperature[i],
            ),
            moves=[
                (emcee.moves.DEMove(), 0.8),
                (emcee.moves.DESnookerMove(), 0.2),
            ],
            pool=pool,
        )
        sampler.run_mcmc(
            np.array(x,dtype='float64'),
            nstw,
            skip_initial_state_check=True,
        )
        samples = sampler.get_chain(flat=True, discard=0)
        j = np.argmin(-1.0*np.array(sampler.get_log_prob(flat=True)))
        partial_samples.append(samples[j])
        partial.append(mychi2(samples[j], *args))
        x0 = copy.deepcopy(samples[j])
        sampler.reset()
    # the best point over all temperatures
    j = np.argmin(np.array(partial))
    return partial_samples[j]
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
def prf(
    x0,  # starting parameter vector in full sampled order
    nstw,  # steps per temperature per walker
    cov,  # proposal covariance of the sampled parameters
    fixed=-1,  # index held at its initial value; -1 varies all parameters
    nwalkers=5,  # number of ensemble walkers
    pool=None,  # MPI pool for walker evaluations, or None
):
    """Return min_chi2 at x0 (same arguments; fixed = profiled index)."""
    res =  min_chi2(
        x0=np.array(x0, dtype='float64'),
        fixed=fixed,
        cov=cov,
        nstw=nstw,
        nwalkers=nwalkers,
        pool=pool,
    )
    return res
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# etheta = the theta* emulator (emultheta), which converts thetastar into
# H0; this script builds it but does not use it
from cobaya.theories.emultheta.emultheta2 import emultheta
etheta = emultheta(
    extra_args={
        'device': "cuda",
        'file': ['external_modules/data/emultrf/CMB_TRF/emul_lcdm_thetaH0_GP.joblib'],
        'extra':['external_modules/data/emultrf/CMB_TRF/extra_lcdm_thetaH0.npy'],
        'ord':  [[
            'omegabh2',
            'omegach2',
            'thetastar',
        ]],
        'extrapar': [{'MLA' : "GP"}],
    },
)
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
        # dim = number of sampled parameters; nwalkers = 3 per parameter, at
        # least one per MPI process
        dim      = model.prior.d()     
        nwalkers = max(3*dim, pool.comm.Get_size())
        nstw = args.nstw

        # 1st: the covariance that sets the profile range: from --cov, or the
        # prior covariance (then the range factor is capped at 1) ------------
        if args.cov is None:
          cov = model.prior.covmat(ignore_external=False) # cov from prior
          factor = min(1.0, args.factor)
        else:
          cov = np.loadtxt(args.root+args.cov)[0:model.prior.d(),0:model.prior.d()]
          factor = args.factor
        sigma = np.sqrt(np.diag(cov))

        # 2nd: the global minimum: read from --minfile (parameters, then the
        # chi2 in the last column), or computed with a longer annealing ------
        if args.minfile is not None: # load minimum from running MCMC
          x0 = np.loadtxt(args.minfile)
          chi20 = x0[-1]
          x0 = x0[0:model.prior.d()]
        else: # Compute the minimum (slow)
          (x0, results) = model.get_valid_point(
              max_tries=1000,
              ignore_fixed_ref=False,
              logposterior_as_dict=True,
          )
          res = np.array(
              list(
                  prf(
                      x0=x0,
                      nstw=int(5.*nstw/4.),
                      nwalkers=nwalkers,
                      pool=pool,
                      cov=cov,
                      fixed=-1,
                  ),
              ),
              dtype="object",
          )
          x0 = np.array(res, dtype='float64')[0:model.prior.d()]
          chi20 = chi2(x0)
          print(f"Global Min: params = {x0}, and chi2 = {chi20}")

        # The minimum file must describe this configuration: its chi2 must be
        # reproduced here within 0.02
        if (0.02 < abs(chi2(x0)-chi20)):
          raise ValueError("Inconsistency Min and Profile setups")

        # 3rd: the profile range, minimum +- factor x sigma per parameter ------
        start = np.zeros(model.prior.d(), dtype='float64')
        stop  = np.zeros(model.prior.d(), dtype='float64')
        start = x0 - factor*sigma
        stop  = x0 + factor*sigma
        
        # clip the range to the prior bounds of the yaml
        bounds0 = model.prior.bounds(confidence=0.999999)
        for i in range(model.prior.d()):
            if (start[i] < bounds0[i][0]):
              start[i] = bounds0[i][0]
            if (stop[i] > bounds0[i][1]):
              stop[i] = bounds0[i][1]

        half_range = (stop[profile_index] - start[profile_index]) / 2.0
       
        numpts = args.numpts-1 if 1 == args.numpts%2 else args.numpts
      
        param  = np.linspace(
            start = x0[profile_index] - half_range,
            stop  = x0[profile_index] + half_range,
            num = numpts,
        )
        numpts=numpts+1
        param = np.insert(
            param,
            numpts//2,
            x0[profile_index],
        )
        
        # 4th: print the setup to the terminal --------------------------------
        print(
            f"nstw (evals/Temp/walkers)={args.nstw}, "
            f" param={names[profile_index]}\n"
            f"profile param values = {param}",
        )
        
        # 5th: one row per grid value: the minimum, with the profiled
        # parameter set to the grid value; the central row is the minimum ---
        xf = np.tile(x0, (numpts, 1))
        xf[:,profile_index] = param

        chi2res = np.zeros(numpts)  
        chi2res[numpts//2] = chi20
        
        # 6th: run from the midpoint to the right; each point starts from its
        # left neighbor's minimum ----------------------------------------------
        tmp = np.array(xf[numpts//2,:], dtype='float64')
        for i in range(numpts//2+1,numpts): 
            tmp[profile_index] = param[i]
            res = prf(
                tmp,
                fixed=profile_index,
                nstw=int(nstw),
                nwalkers=nwalkers,
                pool=pool,
                cov=cov,
            )
            xf[i,:] = np.insert(
                res,
                profile_index,
                param[i],
            )
            tmp = np.array(xf[i,:],dtype='float64')
            chi2res[i] = chi2(xf[i,:])
            print(f"Partial ({i+1}/{numpts}): params={tmp}, and chi2={chi2res[i]}")
        
        # 7th: run from the midpoint to the left, the same way ---------------
        tmp = np.array(xf[numpts//2,:], dtype='float64')
        for i in range(
            numpts//2-1,
            -1,
            -1,
        ):
            tmp[profile_index] = param[i]
            res = prf(
                tmp,
                fixed=profile_index,
                nstw=int(nstw),
                nwalkers=nwalkers,
                pool=pool,
                cov=cov,
            )
            xf[i,:] = np.insert(
                res,
                profile_index,
                param[i],
            )
            tmp = np.array(xf[i,:],dtype='float64')
            chi2res[i] = chi2(xf[i,:])
            print(f"Partial ({i+1}/{numpts}): params={tmp}, and chi2={chi2res[i]}")
        
        # 8th: append the chi2 decomposition (chi2v2) -------------------------
        xf = np.column_stack((xf, 
                              np.array([chi2v2(d) for d in xf], dtype='float64')))

        # 9th: save the output file -------------------------------------------
        os.makedirs(os.path.dirname(f"{args.root}chains/"),exist_ok=True)
        hd = [names[profile_index],"chi2"] + names
        hd = hd + list(model.info()['likelihood'].keys()) + ["prior"]
        np.savetxt(
            f"{args.root}chains/{args.outroot}.{names[profile_index]}.txt",
            np.concatenate([np.c_[param, chi2res],xf], axis=1),
            fmt="%.9e",
            header=f"nstw={args.nstw}, param={names[profile_index]}\n"+' '.join(hd),
            comments="# ",
        )
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------