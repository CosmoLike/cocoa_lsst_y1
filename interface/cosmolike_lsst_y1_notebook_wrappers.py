"""Notebook wrappers for the lsst_y1 Cosmolike interface.

The EXAMPLE_EVALUATE notebooks all drive the same compiled interface
(cosmolike_lsst_y1_interface) through the same steps: run CAMB once
(cnu.get_camb_cosmology), push the resulting power spectra and
distances into the interface with set_cosmology, set the nuisance
parameters, and read off a spectrum, a correlation function, or the
masked chi2. This module holds those steps once, so every notebook of
this project imports the same wrappers instead of redefining them:

    import cosmolike_lsst_y1_notebook_wrappers as nw
    nw.configure()                    # per-notebook yaml overrides
    nw.init_cosmolike(CLprobe="xi", with_data=True)
    nw.get_chi2(omegam=0.31)

Three layers of state matter here:

- The compiled interface is a C library with global state: every
  init_* and set_* call above replaces part of it, and the spectrum
  functions read whatever was set last. Each wrapper therefore
  resets everything it depends on (tables, accuracy, cosmology,
  nuisances) on every call, so no call depends on which wrapper ran
  before it.
- The project fiducial point lives in this module as plain
  constants (LSST_B1_1, ...), shared by every notebook; a notebook
  overrides any of them per call (nw.C_ss_tomo_limber(ell=ell,
  omegam=x)) or imports the names for its own sweeps. The wrappers
  use them as default argument values, which Python evaluates once,
  when the module is imported: assigning nw.omegam = 0.31 later does
  not change the defaults; pass omegam=0.31 to the call instead.
- The few values that differ between notebooks because each mirrors
  its own yaml (the lmax of the internal C_ell tables, the angular
  binning, the nonlinear emulator choice) live in _CONFIG and are
  set once per notebook with configure().

Every wrapper accepts the same accuracy arguments and combines them
the same way: CLAccuracyBoost is multiplied by AccuracyBoost, the
integration accuracy grows as |3 (CLAccuracyBoost - 1)|, and the
C_ell table reaches lmax + 20000 (CLAccuracyBoost - 1).

The wrappers, by family (s = source galaxies, whose shapes are sheared;
g = lens galaxies, whose positions trace the matter):
  harmonic space : C_ss_tomo_limber (shear-shear C_ell, E and B modes),
                   C_gs_tomo_limber (galaxy-shear), C_gg_tomo (clustering);
  real space     : xi (xi_+ and xi_-), gamma_t (tangential shear around
                   lens galaxies), w_theta (angular clustering);
  likelihood     : get_chi2 (chi2 of the masked data vector);
  responses      : dlnC_dlss_tomo_limber, dlnxi_dlnk_pm_tomo_limber,
                   rf_C_ss_tomo_limber, rf_xi_tomo_limber (sensitivity
                   of the shear statistics to the power at wavenumber k);
  Fisher forecast: get_dv, get_ddv, get_Fisher, get_ddv_dkit,
                   get_Fisher2, plot_Fisher (cosmic shear);
  baryons        : get_baryon_suppression, compute_probes.
"tomo" = tomographic: the galaxies are split into redshift bins and every
bin pair gets its own spectrum. "limber" = the Limber approximation, which
reduces the projection integrals over spherical Bessel functions to one
line-of-sight integral of P(k, z) at k = (ell + 1/2)/chi.
"""

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from getdist import IniFile

# the shared notebook utilities live in cosmolike_core; the compiled
# interface is on the path already (each project's interface/
# directory is part of the Cocoa PYTHONPATH). ROOTDIR = the Cocoa
# folder, set by start_cocoa.sh; a KeyError here means Cocoa is not
# activated in this session.
sys.path.insert(0, os.environ["ROOTDIR"] + "/external_modules/code/cosmolike_core")
# cnu = the shared notebook package (CAMB run, plots, Fisher helpers);
# ci = this project's compiled cosmolike library
import cosmolike_notebook_utils as cnu
from cosmolike_notebook_utils.fisher import nonlimber_derivative_mode
import cosmolike_lsst_y1_interface as ci


# ----------------------------------------------------------------------
# Project fiducial point (the evaluate override of the example yamls)
# ----------------------------------------------------------------------
# Cosmology: As_1e9 = 10^9 A_s, ns, H0 [km/s/Mpc], omegab and omegam
# (Omega_b, Omega_m), mnu [eV] (sum of the neutrino masses), w and
# w0pwa = w0 + wa (equal values: wa = 0). Nuisance parameters, one per
# tomographic bin: LSST_DZ_S<i> and LSST_DZ_L<i> = photo-z shifts of
# the source and lens n(z), LSST_M<i> = shear calibration, LSST_B1_<i>
# = linear galaxy bias, LSST_PM_<i> = point mass; LSST_A1_1, LSST_A1_2
# = the NLA intrinsic-alignment amplitude and redshift exponent.
As_1e9 = 2.1
ns = 0.96605
H0 = 67.32
omegab = 0.04
omegam = 0.3
mnu = 0.06
w = -1.0
w0pwa = -1.0
LSST_A1_1 = 0.606102   # NLA amplitude
LSST_A1_2 = -1.51541   # NLA redshift power-law index
LSST_DZ_S1 = 0.0414632
LSST_DZ_S2 = 0.00147332
LSST_DZ_S3 = 0.0237035
LSST_DZ_S4 = -0.0773436
LSST_DZ_S5 = -8.67127e-05
LSST_M1 = 0.0191832
LSST_M2 = -0.0431752
LSST_M3 = -0.034961
LSST_M4 = -0.0158096
LSST_M5 = -0.0158096
LSST_DZ_L1 = 0.00457604
LSST_DZ_L2 = 0.000309875
LSST_DZ_L3 = 0.00855907
LSST_DZ_L4 = -0.00316269
LSST_DZ_L5 = -0.0146753
LSST_B1_1 = 1.72716
LSST_B1_2 = 1.65168
LSST_B1_3 = 1.61423
LSST_B1_4 = 1.92886
LSST_B1_5 = 2.11633
LSST_PM_1 = 0.0
LSST_PM_2 = 0.0
LSST_PM_3 = 0.0
LSST_PM_4 = 0.0
LSST_PM_5 = 0.0

# default nuisance vectors built from the constants above; wrappers
# take None and fall back to these, so a call overrides one vector
# without retyping the rest. Five entries each, one per tomographic bin,
# except the IA vectors, whose entries are the parameter slots of the
# IA model (IA_redshift_evolution = 3: slot 1 = amplitude, slot 2 =
# redshift exponent, the rest unused).
A1_FID = [LSST_A1_1, LSST_A1_2, 0, 0, 0]
A2_FID = [0, 0, 0, 0, 0]
BTA_FID = [0, 0, 0, 0, 0]
SHEAR_PHOTOZ_FID = [LSST_DZ_S1, LSST_DZ_S2, LSST_DZ_S3, LSST_DZ_S4,
                    LSST_DZ_S5]
M_FID = [LSST_M1, LSST_M2, LSST_M3, LSST_M4, LSST_M5]
LENS_PHOTOZ_FID = [LSST_DZ_L1, LSST_DZ_L2, LSST_DZ_L3, LSST_DZ_L4,
                   LSST_DZ_L5]
B1_FID = [LSST_B1_1, LSST_B1_2, LSST_B1_3, LSST_B1_4, LSST_B1_5]
ZEROS5 = [0, 0, 0, 0, 0]
PM_FID = [LSST_PM_1, LSST_PM_2, LSST_PM_3, LSST_PM_4, LSST_PM_5]

# ----------------------------------------------------------------------
# Per-notebook configuration
# ----------------------------------------------------------------------
# The shear example uses lmax = 50000. The two 3x2pt examples set
# lmax = 65000 through configure(), matching their evaluation YAMLs.
_CONFIG = {
    # Base early-exit tolerances; Fisher reads temporarily use zero.
    "nonlimber_tolerance_gg": 0.0001,
    "nonlimber_tolerance_gs": 0.0001,
    # FKEM multipole cap, separate from the low-rank engine cap.
    "lmax_nonlimber": 225,
    # Upper redshift, independent of sampling; matches this project YAML.
    "nonlimber_zmax": 4.5,
    "lmax": 50000,              # base of the internal C_ell tables
    "ntheta": 26,               # angular bins of the real-space vector
    "theta_min_arcmin": 2.5,
    "theta_max_arcmin": 900.0,
    "non_linear_emul": 2,       # 1 = EuclidEmulator2, 2 = halofit
    "path": "../../external_modules/data/lsst_y1",
    "data_file": "lsst_y1_M1_GGL0.05.dataset",
    "ggl_exclude": [],          # this project keeps every ggl pair
    "IA_model": 0,
    "IA_redshift_evolution": 3,
    "IA_code": 0,               # 0 = C FASTPT (NLA always uses 0)
    # Redshift-evolution codes for b1, b2, bs2, b3, bmag and bK.
    # Code 0 selects a constant per bin; b3 code 1 derives it from b1.
    "bias_model": [0, 0, 0, 1, 0, 0],
    # interpolation 0 = cspline, 1 = linear, 2+ = Steffen monotone;
    # z column 0 = Z_LOW (left bin edges), 1 = Z_MID (sample points)
    "photoz_histogram_akima": 0,
    "photoz_histogram_akima_factor": 3,  # 3, 5 or 7; independent of accuracy
    "photoz_interpolation_type": 0,
    "photoz_zmid_convention": 0,
    # C-FAST-PT internal (convolution) grid / output grid; 1.0 = equal
    "internal_accuracyboost": 1.0,
    # the projection of galaxy-galaxy lensing (gs) and clustering (gg),
    # mirroring the likelihood yaml keys: 0 = non-Limber below the FKEM
    # multipole cap, as the likelihood computes them; 1 = Limber at every
    # multipole
    "adopt_limber_gs": 0,
    "adopt_limber_gg": 0,
    # the non-Limber FFTLog chi grid, refined on top of the accuracy boost
    "nonlimber_accuracyboost": 1.0,
    # 0 = perturbative galaxy bias, 1 = halo-model (HOD) galaxy power
    "include_HOD_GX": 0,
    # 0 = the init_IA model, 1 = halo-model intrinsic alignment
    "include_halo_IA": 0,
    # experimental low-rank non-Limber clustering: on/off, kept SVD
    # ranks, and its multipole cap
    "nonlimber_lowrank_gg": 0,
    "nonlimber_lowrank_rank": 5,
    "nonlimber_lowrank_lmax": 200,
}

# filled by init_cosmolike: the HDF5 file with every hydro simulation
# used by init_baryons_contamination
allsims = None
_DATA_BINNING = None


_FISHER_ACCURACY = None


def fisher_accuracy_settings(probe):
    """Return the measured Higher controls for the named survey probe.

    Arguments:
      probe = "shear" for cosmic shear or "3x2pt" for the joint vector.

    Returns:
      A dictionary from tests/fisher_reference/forecast_accuracy.json
      with the CAMB transfer grid, native integration settings and
      multipole cap for the first joint refinement above Default.
    """
    if probe not in ("shear", "3x2pt"):
        raise ValueError(f"Unknown Fisher probe {probe!r}; choose shear or 3x2pt.")
    record = Path(__file__).resolve().parents[1] / "tests/fisher_reference"
    with (record / "forecast_accuracy.json").open() as stream:
        stages = json.load(stream)["probes"][probe]["stages"]
    for stage in stages:
        if 4 == stage["controls"]["integration"]:
            return stage["controls"]
    raise ValueError(f"The forecast record has no Higher setting for {probe}.")


@contextmanager
def fisher_accuracy(settings):
    """Apply the measured numerical controls for a notebook Fisher calculation.

    Arguments:
      settings = the dictionary returned by fisher_accuracy_settings.
                 Data-vector calls inside the scope take AccuracyBoost=1.

    Returns:
      A context manager that yields no value.

    Side effects:
      Installs the separate CAMB and native controls and disables both
      galaxy early exits. On exit, including on exceptions, the enclosing
      forecast or the configured session defaults apply again.
    """
    global _FISHER_ACCURACY
    previous = _FISHER_ACCURACY
    _FISHER_ACCURACY = dict(settings)
    try:
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=settings["radial"])
        ci.init_ntable_lmax(lmax=settings["native_lmax"])
        cnu.set_notebook_accuracy(
            ci,
            accuracy_boost=settings["native_global_boost"],
            integration_accuracy=settings["integration"],
            internal_accuracyboost=_CONFIG["internal_accuracyboost"],
        )
        with nonlimber_derivative_mode(
            interface=ci,
            production_gg=0.0 if previous else _CONFIG["nonlimber_tolerance_gg"],
            production_gs=0.0 if previous else _CONFIG["nonlimber_tolerance_gs"],
        ):
            yield
    finally:
        _FISHER_ACCURACY = previous
        if previous is None:
            ci.init_nonlimber_accuracy_boost(
                nonlimber_boost=float(_CONFIG["nonlimber_accuracyboost"]),
            )
            ci.init_ntable_lmax(lmax=int(_CONFIG["lmax"]))
            cnu.set_notebook_accuracy(
                ci,
                accuracy_boost=1.0,
                integration_accuracy=0,
                internal_accuracyboost=_CONFIG["internal_accuracyboost"],
            )
        else:
            ci.init_nonlimber_accuracy_boost(nonlimber_boost=previous["radial"])
            ci.init_ntable_lmax(lmax=previous["native_lmax"])
            cnu.set_notebook_accuracy(
                ci,
                accuracy_boost=previous["native_global_boost"],
                integration_accuracy=previous["integration"],
                internal_accuracyboost=_CONFIG["internal_accuracyboost"],
            )


def configure(**overrides):
    """Sets this notebook's yaml-mirroring values, once per notebook.

    Every keyword must already exist in _CONFIG; an unknown name is
    almost always a typo, so it raises instead of being stored
    silently.

    The endpoint can also change after initialization. Updating the compiled
    setting here makes the next prediction rebuild the affected projections,
    including helpers that prepare CAMB directly instead of using _set_state.
    It must be finite and at least 4.0; invalid values leave _CONFIG intact.

    Arguments:
      overrides = keyword form of any _CONFIG entry, e.g.
                  configure(lmax=70000).

    Returns:
      nothing; later wrapper calls read the stored values.

    Raises:
      KeyError naming the unknown keyword and the valid names.
      ValueError for a nonfinite endpoint or one below 4.0.
    """
    if "nonlimber_zmax" in overrides:
        endpoint = float(overrides["nonlimber_zmax"])
        if not np.isfinite(endpoint) or 4.0 > endpoint:
            raise ValueError(f"nonlimber_zmax = {endpoint}; choose a finite value >= 4.0")

    if overrides.get("photoz_histogram_akima", 0) not in (0, 1):
        raise ValueError("photoz_histogram_akima must be 0 or 1")

    for name, value in overrides.items():
        if name not in _CONFIG:
            raise KeyError(
                f"configure() got unknown option '{name}'; valid options: "
                + ", ".join(sorted(_CONFIG)),
            )
        _CONFIG[name] = value
    if "nonlimber_zmax" in overrides:
        ci.init_nonlimber_zmax(zmax=endpoint)


def init_cosmolike(
    CLprobe=None,     # probe set ("xi", "3x2pt", ...); None skips init_probes
    with_data=False,  # True also loads covariance, mask and data vector
    lmax=None,        # base lmax of the C_ell tables; None = _CONFIG
):
    """Set up the compiled interface once per notebook session.

    Reads the project's .dataset file (the small text file listing
    the n(z), covariance, mask, and data-vector files), then runs
    the interface init sequence every notebook shares: the excluded
    ggl pairs, the angular binning, the n(z) tables, the IA model,
    and the projection choices (Limber or non-Limber for galaxy-galaxy
    lensing and clustering) that the likelihood sets from its yaml. The chi2 machinery (probes, covariance, mask, data
    vector) only loads when asked, because the plotting-only
    notebooks never need it. The excluded ggl pairs apply only when
    _CONFIG["ggl_exclude"] is not empty; this project's compiled
    interface has no init_ggl_exclude function, so a non-empty list
    stops with an AttributeError.

    Arguments:
      CLprobe   = "xi", "3x2pt", ... to select the probe set and (except for
                  "xi") the galaxy-bias model, or None to skip init_probes for
                  a plotting-only session.
      with_data = True also loads covariance, mask, and data vector, which
                  get_chi2 and compute_probes need.
      lmax      = base lmax of the internal C_ell tables, or None for the
                  configure()d value.

    Returns:
      the parsed IniFile, for notebooks that read extra entries.

    Side effects:
      replaces the compiled interface's global state and sets this
      module's allsims to the hydro-simulation file of the dataset.
    """
    global allsims, _DATA_BINNING
    if lmax is None:
        lmax = _CONFIG["lmax"]
    ini = IniFile(os.path.normpath(os.path.join(_CONFIG["path"], _CONFIG["data_file"])))
    _DATA_BINNING = (
        int(ini.int("n_theta")),
        ini.float("theta_min_arcmin"),
        ini.float("theta_max_arcmin"),
    )
    allsims = ini.relativeFileName('all_sims_hdf5_file')
    ci.initial_setup()
    ci.init_nonlimber_zmax(zmax=float(_CONFIG["nonlimber_zmax"]))
    ci.init_nonlimber_tolerance(
        gg_tol=float(_CONFIG["nonlimber_tolerance_gg"]),
        gs_tol=float(_CONFIG["nonlimber_tolerance_gs"]),
    )
    ci.init_lmax_nonlimber(lmax=int(_CONFIG["lmax_nonlimber"]))
    if _CONFIG["ggl_exclude"]:
        # flatten() turns the [[lens, source], ...] pair list into
        # the flat [l0, s0, l1, s1, ...] array the C layer expects
        ci.init_ggl_exclude(np.array(_CONFIG["ggl_exclude"]).flatten())
    if CLprobe is not None:
        ci.init_probes(possible_probes=CLprobe)
    ci.init_binning(
        int(ini.int("n_theta")),
        ini.float("theta_min_arcmin"),
        ini.float("theta_max_arcmin"),
    )
    ci.init_cosmo_runmode(is_linear=False)
    ci.init_IA(
        ia_model=int(_CONFIG["IA_model"]),
        ia_redshift_evolution=int(_CONFIG["IA_redshift_evolution"]),
        ia_code=int(_CONFIG["IA_code"]),
    )
    ci.init_photoz_histogram_akima(
        enabled=int(_CONFIG["photoz_histogram_akima"]),
        preparation_factor=int(_CONFIG["photoz_histogram_akima_factor"]),
    )
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=ini.relativeFileName('nz_lens_file'),
        lens_ntomo=int(ini.int("lens_ntomo")),
        source_multihisto_file=ini.relativeFileName('nz_source_file'),
        source_ntomo=int(ini.int("source_ntomo")),
    )
    if with_data:
        ci.init_data_real(
            ini.relativeFileName('cov_file'),
            ini.relativeFileName('mask_file'),
            ini.relativeFileName('data_file'),
        )
    if CLprobe is not None and "xi" != CLprobe:
        ci.init_bias(bias_model=_CONFIG["bias_model"])
    ci.init_ntable_lmax(lmax=int(lmax))
    ci.init_photoz_conventions(
        int(_CONFIG["photoz_interpolation_type"]),
        int(_CONFIG["photoz_zmid_convention"]),
    )
    # init_fpt_internal_boost comes first, as in the likelihood: this is
    # normally the first init_accuracy_boost of the process, which stores
    # the C-FAST-PT internal grid fraction (internal_accuracyboost) it
    # finds as the base every later call multiplies by the boost; called
    # the other way round, the base would be the C default 0.5 that
    # initial_setup restores
    ci.init_fpt_internal_boost(float(_CONFIG["internal_accuracyboost"]))
    # The projection options, set as the likelihood sets them: they are
    # cosmolike C globals, so without these calls the notebook would use
    # the interface defaults (Limber galaxy-galaxy lensing at every
    # multipole) and its gamma_t would differ from the likelihood's.
    ci.init_nonlimber_accuracy_boost(
        nonlimber_boost=float(_CONFIG["nonlimber_accuracyboost"]),
    )
    ci.init_adopt_limber_gs(adopt_limber_gs=int(_CONFIG["adopt_limber_gs"]))
    ci.init_adopt_limber_gg(adopt_limber_gg=int(_CONFIG["adopt_limber_gg"]))
    ci.init_include_HOD_GX(include_HOD_GX=int(_CONFIG["include_HOD_GX"]))
    ci.init_include_halo_IA(include_halo_IA=int(_CONFIG["include_halo_IA"]))
    ci.init_lowrank_nonlimber_gg(
        flag=int(_CONFIG["nonlimber_lowrank_gg"]),
        nrank=int(_CONFIG["nonlimber_lowrank_rank"]),
        lmax=int(_CONFIG["nonlimber_lowrank_lmax"]),
    )
    # Boost 1 and integration level 0 initialize the session. Each
    # wrapper call sets both again in _set_state.
    ci.init_accuracy_boost(1.0, 0)
    return ini


def _set_state(
    omegam,                  # total matter density today, Omega_m
    omegab,                  # baryon density today, Omega_b
    H0,                      # Hubble constant today [km/s/Mpc]
    ns,                      # primordial spectral index, n_s
    As_1e9,                  # 10^9 A_s, primordial amplitude
    w,                       # dark-energy equation of state today, w0
    w0pwa,                   # w0 + wa (equal to w when wa = 0)
    AccuracyBoost,           # overall accuracy multiplier (CAMB and CosmoLike)
    kmax,                    # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint,            # CAMB wavenumbers per log interval
    CAMBAccuracyBoost,       # CAMB accuracy multiplier
    CLAccuracyBoost,         # CosmoLike table-density multiplier
    CLIntegrationAccuracy,   # CosmoLike integration-accuracy level
    non_linear_emul,         # nonlinear P(k): 1 = EE2, 2 = halofit
    binning=None,            # (ntheta, theta_min, theta_max) or None for dataset bins
    M=None,                  # shear calibration m per source bin; None skips
    shear_photoz_bias=None,  # source photo-z shifts per bin; None skips
    A1=None,                 # IA amplitude slots; None skips the IA setter
    A2=None,                 # TATT tidal-torquing slots
    BTA=None,                # TATT density-weighting slots b_TA
    lens_photoz_bias=None,   # lens photo-z shifts per bin; None skips
    B1=None,                 # linear bias b1 per lens bin; None skips the bias group
    B2=None,                 # second-order bias b2, one per lens bin
    B_MAG=None,              # magnification bias, one per lens bin
    B3nl=None,               # third-order nonlocal bias, one per lens bin
    BK=None,                 # k^2 (derivative) bias, one per lens bin
    PM=None,                 # point-mass amplitudes per lens bin; None skips
    baryon_sims=None,        # hydro simulation for P(k); None resets baryons
    allsims_file=None,       # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Runs CAMB and pushes one complete state into the interface.

    This is the body every wrapper shares. The compiled interface
    keeps global state, so the sequence rebuilds everything a
    spectrum call reads: the accuracy settings and lookup tables, the
    binning when a real-space probe asked for it, the cosmology
    (power spectra, growth, distances from one CAMB run), and each
    nuisance group whose vectors were passed. A group passed as None
    is skipped, which leaves that part of the state at whatever the
    interface holds (a cosmic-shear wrapper never touches galaxy
    bias).

    Two differences from the likelihood: the neutrino mass is not an
    argument (the module constant mnu, 0.06 eV, is always used), and
    set_cosmology receives neither omegab nor the cold dark matter +
    baryon spectrum P_cb, so cosmolike holds Omega_b = 0 and no P_cb
    table. The spectra and correlation functions of this module read
    neither; a halo-model calculation would stop with an error, because
    cosmolike's sigma2 refuses to run without P_cb.

    Arguments:
      omegam ... non_linear_emul = the cosmology and accuracy
                 arguments, forwarded to cnu.get_camb_cosmology
                 (kmax in 1/Mpc; see its docstring for the grids).
      binning  = (ntheta, theta_min_arcmin, theta_max_arcmin) to
                 re-run init_binning (the real-space wrappers), or
                 None for the loaded dataset's binning.
      M, shear_photoz_bias, A1, A2, BTA = shear nuisance vectors
                 (M and the photo-z shifts gate the shear setters;
                 A1 gates the IA setter).
      lens_photoz_bias, B1, B2, B_MAG, B3nl, BK = clustering
                 nuisance vectors; passing them also selects the
                 configured galaxy-bias model.
      PM       = point-mass amplitudes, one per lens bin, or None.
      baryon_sims = a hydro simulation name to contaminate the
                 matter power with, or None to reset that state.
      allsims_file = HDF5 file for baryon_sims, or None for the one
                 init_cosmolike recorded.

    Returns:
      nothing; the interface state is the result.
    """
    ci.init_nonlimber_zmax(zmax=float(_CONFIG["nonlimber_zmax"]))
    explicit = _FISHER_ACCURACY is not None
    lens_accuracy = 1.0
    if explicit:
        CLAccuracyBoost = _FISHER_ACCURACY["native_global_boost"]
        CLIntegrationAccuracy = _FISHER_ACCURACY["integration"]
        CAMBAccuracyBoost = _FISHER_ACCURACY["CAMB_AccuracyBoost"]
        kmax = _FISHER_ACCURACY["CAMB_transfer_kmax"]
        k_per_logint = _FISHER_ACCURACY["CAMB_k_per_logint"]
        lens_accuracy = _FISHER_ACCURACY["CAMB_lens_potential_accuracy"]
    (
        log10k_interp_2D,
        z_interp_2D,
        lnPL,
        lnPNL,
        G_growth,
        z_growth,
        z_interp_1D,
        chi,
        omegan2,
        lnPL_cb,
    ) = cnu.get_camb_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        mnu=mnu,
        AccuracyBoost=AccuracyBoost,
        kmax=kmax,
        k_per_logint=k_per_logint,
        CAMBAccuracyBoost=CAMBAccuracyBoost,
        CLAccuracyBoost=CLAccuracyBoost,
        non_linear_emul=non_linear_emul,
        camb_grid_reference_boost=1.05,
        lens_potential_accuracy=lens_accuracy,
        explicit_accuracy=explicit,
    )
    # the accuracy combination every wrapper shares: the overall boost
    # multiplies the cosmolike boost, and the integration accuracy and
    # the C_ell table length grow with it
    if explicit:
        lmax = _FISHER_ACCURACY["native_lmax"]
    else:
        CLAccuracyBoost = CLAccuracyBoost * AccuracyBoost
        CLIntegrationAccuracy = max(0, CLIntegrationAccuracy + abs(3*(CLAccuracyBoost - 1.0)))
        lmax = int(_CONFIG["lmax"] + 20000*(CLAccuracyBoost - 1))
    ci.init_ntable_lmax(lmax)
    ci.init_photoz_histogram_akima(
        enabled=int(_CONFIG["photoz_histogram_akima"]),
        preparation_factor=int(_CONFIG["photoz_histogram_akima_factor"]),
    )
    ci.init_photoz_conventions(
        int(_CONFIG["photoz_interpolation_type"]),
        int(_CONFIG["photoz_zmid_convention"]),
    )
    cnu.set_notebook_accuracy(
        ci,
        accuracy_boost=CLAccuracyBoost,
        integration_accuracy=int(CLIntegrationAccuracy),
        internal_accuracyboost=_CONFIG["internal_accuracyboost"],
    )
    if binning is None:
        binning = _DATA_BINNING
    if binning is not None:
        ci.init_binning(
            ntheta_bins=int(binning[0]),
            theta_min_arcmin=binning[1],
            theta_max_arcmin=binning[2],
        )
    if B1 is not None:
        ci.init_bias(bias_model=_CONFIG["bias_model"])
    # the growth table has its own z grid (z_growth, the dense 1D grid
    # cut at the last z_2D node), handed over as z_G, as the likelihood
    # does
    ci.set_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        log10k_2D=log10k_interp_2D,
        z_2D=z_interp_2D,
        lnP_linear=lnPL,
        lnP_nonlinear=lnPNL,
        G=G_growth,
        z_G=z_growth,
        z_1D=z_interp_1D,
        chi=chi,
        omegan2=omegan2,
        lnP_linear_cb=lnPL_cb,
    )
    if M is not None:
        ci.set_nuisance_shear_calib(M=M)
    if shear_photoz_bias is not None:
        ci.set_nuisance_shear_photoz(bias=shear_photoz_bias)
    if lens_photoz_bias is not None:
        ci.set_nuisance_clustering_photoz(bias=lens_photoz_bias)
    if B1 is not None:
        ci.set_nuisance_bias(
            B1=B1,
            B2=B2,
            B_MAG=B_MAG,
            B3nl=B3nl,
            BK=BK,
        )
    if A1 is not None:
        ci.set_nuisance_ia(
            A1=A1,
            A2=A2,
            B_TA=BTA,
        )
    if PM is not None:
        ci.set_point_mass(PMV=PM)
    if baryon_sims is None:
        ci.reset_bary_struct()
    else:
        if allsims_file is None:
            allsims_file = allsims
        ci.init_baryons_contamination(sim=baryon_sims, allsims=allsims_file)


def _shear_defaults(
    M,                  # shear calibration m per source bin, or None
    shear_photoz_bias,  # source photo-z shifts per bin, or None
    A1,                 # IA amplitude slots, or None
    A2,                 # TATT tidal-torquing slots, or None
    BTA,                # TATT density-weighting slots b_TA, or None
):
    """Replaces None shear vectors with the fiducial ones.

    Arguments:
      M, shear_photoz_bias, A1, A2, BTA = shear nuisance vectors, each a list
                                          of five values or None.

    Returns:
      the same five vectors, in the argument order, with each None
      replaced by M_FID, SHEAR_PHOTOZ_FID, A1_FID, A2_FID or BTA_FID.
    """
    if M is None:
        M = M_FID
    if shear_photoz_bias is None:
        shear_photoz_bias = SHEAR_PHOTOZ_FID
    if A1 is None:
        A1 = A1_FID
    if A2 is None:
        A2 = A2_FID
    if BTA is None:
        BTA = BTA_FID
    return M, shear_photoz_bias, A1, A2, BTA


def _clustering_defaults(
    lens_photoz_bias,  # lens photo-z shifts per bin, or None
    B1,                # linear galaxy bias b1 per lens bin, or None
    B2,                # second-order bias b2 per lens bin, or None
    B_MAG,             # magnification bias per lens bin, or None
    B3nl,              # third-order nonlocal bias per lens bin, or None
    BK,                # k^2 (derivative) bias per lens bin, or None
):
    """Replaces None clustering vectors with the fiducial ones.

    Arguments:
      lens_photoz_bias, B1, B2, B_MAG, B3nl, BK = lens nuisance vectors
                                                  (photo-z shifts and bias
                                                  terms), each a list of five
                                                  values or None.

    Returns:
      the same six vectors, in the argument order, with each None
      replaced by LENS_PHOTOZ_FID, B1_FID or (for the higher-order and
      magnification bias terms) ZEROS5.
    """
    if lens_photoz_bias is None:
        lens_photoz_bias = LENS_PHOTOZ_FID
    if B1 is None:
        B1 = B1_FID
    if B2 is None:
        B2 = ZEROS5
    if B_MAG is None:
        B_MAG = ZEROS5
    if B3nl is None:
        B3nl = ZEROS5
    if BK is None:
        BK = ZEROS5
    return lens_photoz_bias, B1, B2, B_MAG, B3nl, BK


def C_ss_tomo_limber(
    ell,                      # 1D array of multipoles
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the cosmic-shear angular power spectra (EE, BB) at ell.

    Rebuilds the full interface state (see _set_state) and evaluates
    ci.C_ss_tomo_limber. The nuisance vectors default to the module
    fiducials when passed as None.

    Arguments:
      ell = 1D array of multipoles; the rest as in _set_state, with
      the shear group only (this wrapper never touches clustering).
      allsims = HDF5 file of the baryon_sims simulation, or None for
      the file init_cosmolike recorded.

    Returns:
      (EE, BB): two 3D arrays (n_ell, n_source, n_source), indexed
      [ell, bin i, bin j]; only entries with i <= j are filled, the
      others are 0. EE is the E-mode (lensing) spectrum; BB, the
      B-mode spectrum, is nonzero only through intrinsic-alignment
      terms beyond NLA.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return ci.C_ss_tomo_limber(l=ell)


def xi(
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the shear correlation functions xi_+ and xi_- on a theta grid.

    Same state build as C_ss_tomo_limber plus a re-binning, so the
    binning can change between calls without restarting the kernel;
    the binning arguments default to the configure()d values.

    Arguments:
      ntheta, theta_min_arcmin, theta_max_arcmin = number of log-spaced
      angular bins and their range [arcmin]; the rest as in
      C_ss_tomo_limber.

    Returns:
      (theta, xi_plus, xi_minus): theta = the area-weighted bin centers
      in arcmin; xi_plus, xi_minus = 3D arrays (n_theta, n_source,
      n_source), both bin orderings filled.
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    (xip, xim) = ci.xi_pm_tomo()
    return (ci.get_binning_real_space(), xip, xim)


def C_gs_tomo_limber(
    ell,                      # 1D array of multipoles
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the galaxy-galaxy lensing spectra C_gs at multipoles ell.

    Builds both the shear and the clustering state (both samples enter
    ggl) and evaluates ci.C_gs_tomo_limber.

    Arguments:
      ell = 1D array of multipoles; galaxy_bias_b1, galaxy_bias_b2,
      galaxy_bias_bmag, galaxy_bias_b3nl, galaxy_bias_bk = the bias
      vectors B1, B2, B_MAG, B3nl, BK of _set_state; the rest as in
      C_ss_tomo_limber.

    Returns:
      3D array (n_ell, n_lens, n_source); only the lens-source pairs of
      the data vector are filled, the other entries are 0.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return ci.C_gs_tomo_limber(l=ell)


def C_gg_tomo(
    ell,                      # 1D array of multipoles
    limber,                   # 1 = Limber, any other value = non-Limber
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the galaxy-clustering spectra C_gg at multipoles ell.

    Clustering state only. limber = 1 evaluates the Limber
    approximation, anything else the non-Limber computation, so the
    two can be compared on the same state.

    Arguments:
      ell = 1D array of multipoles; limber = 1 (Limber) or another
      value (non-Limber); the bias vectors as in C_gs_tomo_limber.

    Returns:
      3D array (n_ell, n_lens, n_lens); only the diagonal entries
      (auto-spectra of each lens bin) are filled, the others are 0.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    if 1 == limber:
        return ci.C_gg_tomo_limber(l=ell)
    else:
        return ci.C_gg_tomo(l=ell)


def gamma_t(
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    PM=None,                  # point-mass amplitudes, one per lens bin; None = PM_FID
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the tangential shear gamma_t on a theta grid.

    Full 3x2pt nuisance state (shear, clustering, point masses) plus
    a re-binning, then ci.w_gammat_tomo.

    Arguments:
      PM = point-mass amplitudes, one per lens bin, or None for PM_FID;
      the binning as in xi, the bias vectors as in C_gs_tomo_limber.

    Returns:
      (theta, gammat): theta in arcmin, gammat a 3D array
      (n_theta, n_lens, n_source); only the lens-source pairs of the
      data vector are filled, the other entries are 0.
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    if PM is None:
        PM = PM_FID
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        PM=PM,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return (ci.get_binning_real_space(), ci.w_gammat_tomo())


def w_theta(
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the angular clustering w(theta) on a theta grid.

    Clustering state plus a re-binning, then ci.w_gg_tomo.

    Arguments:
      the binning as in xi, the bias vectors as in C_gs_tomo_limber.

    Returns:
      (theta, wtheta): theta in arcmin, wtheta a 3D array
      (n_theta, n_lens, n_lens); only the diagonal (each lens bin with
      itself) is filled, and the plots read it.
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return (ci.get_binning_real_space(), ci.w_gg_tomo())


def get_chi2(
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    PM=None,                  # point-mass amplitudes, one per lens bin; None = PM_FID
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Return the chi2 of the masked theory data vector against the data.

    Requires init_cosmolike(CLprobe=..., with_data=True) first: the
    probe selection fixes which blocks enter the masked vector, and
    with_data loads the covariance, mask, and data vector this chi2
    compares against. The full 3x2pt nuisance state is set every
    call; blocks outside the selected probes never read theirs (a
    "xi" run ignores the clustering state).

    Arguments:
      the cosmology, nuisance and accuracy arguments of gamma_t.

    Returns:
      float chi2 = (theory - data)^T C^-1 (theory - data) over the
      unmasked entries.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    if PM is None:
        PM = PM_FID
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        PM=PM,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    datavector = np.array(ci.compute_data_vector_masked())
    return ci.compute_chi2(datavector)


# ----------------------------------------------------------------------
# Fisher forecasting (cosmic shear)
def dlnC_dlss_tomo_limber(
    k,                        # 1D array of wavenumbers [h/Mpc]
    ell,                      # 1D array of multipoles
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the response d ln C_ss / d ln k at wavenumbers k, multipoles ell.

    The response is the contribution of the matter power at wavenumber k
    to the shear spectrum per unit ln k. Shear state as in
    C_ss_tomo_limber, then the interface's response evaluation.

    Arguments:
      k = 1D array of wavenumbers [h/Mpc]; ell = 1D array of multipoles;
      the rest as in C_ss_tomo_limber (kmax defaults to 10/Mpc here).

    Returns:
      (EE, BB): two 4D arrays (n_k, n_ell, n_source, n_source), as
      ci.dlnC_ss_dlnk_tomo_limber returns them; only entries with
      source bin i <= j are filled.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return ci.dlnC_ss_dlnk_tomo_limber(k=k, l=ell)


def dlnxi_dlnk_pm_tomo_limber(
    k,                        # 1D array of wavenumbers [h/Mpc]
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the response d ln xi_+- / d ln k at wavenumbers k.

    Shear state plus a re-binning, as in xi.

    Arguments:
      k = 1D array of wavenumbers [h/Mpc]; the rest as in xi.

    Returns:
      (theta, dlnxip_dlnk, dlnxim_dlnk): theta in arcmin and two 4D
      arrays (n_k, n_theta, n_source, n_source), both bin orderings
      filled.
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    (dlnxip_dlnk, dlnxim_dlnk) = ci.dlnxi_dlnk_pm_tomo_limber(k=k)
    return (ci.get_binning_real_space(), dlnxip_dlnk, dlnxim_dlnk)


def rf_C_ss_tomo_limber(
    k,                        # 1D array of cutoffs k_max [h/Mpc]
    ell,                      # 1D array of multipoles
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the cumulative response RF(k_max) of C_ss.

    RF(k_max) = S(k_max)/S(k_hi), where S(K) integrates
    |d ln C_ss/d ln k| over ln k up to K on the tabulated k range,
    whose upper end is k_hi (arXiv:2011.06469, eq. 17): the fraction
    of the spectrum's response coming from wavenumbers below k_max,
    rising from 0 to 1. Shear state as in C_ss_tomo_limber, then
    ci.rf_C_ss_tomo_limber.

    Arguments:
      k = 1D array of cutoffs k_max [h/Mpc]; ell = 1D array of
      multipoles; the rest as in C_ss_tomo_limber.

    Returns:
      (EE, BB): two 4D arrays (n_k, n_ell, n_source, n_source), as
      ci.rf_C_ss_tomo_limber returns them; only entries with source
      bin i <= j are filled.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return ci.rf_C_ss_tomo_limber(k=k, l=ell)


def rf_xi_tomo_limber(
    k,                        # 1D array of cutoffs k_max [h/Mpc]
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,   # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Compute the cumulative response RF(k_max) of xi_+-.

    The real-space version of rf_C_ss_tomo_limber. Shear state plus a
    re-binning, then ci.rf_xi_tomo_limber.

    Arguments:
      k = 1D array of cutoffs k_max [h/Mpc]; the rest as in xi.

    Returns:
      (theta, rf_xip, rf_xim): theta in arcmin and two 4D arrays
      (n_k, n_theta, n_source, n_source), both bin orderings filled.
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    (rf_xip, rf_xim) = ci.rf_xi_tomo_limber(k=k)
    return (ci.get_binning_real_space(), rf_xip, rf_xim)



# ----------------------------------------------------------------------
# One flat parameter vector of 17 entries drives the Fisher machinery:
# the five sampled cosmological parameters (indices 0-4), the two NLA
# numbers (5-6), the five source photo-z shifts (7-11) and the five
# shear calibrations (12-16), in this order. The names, LaTeX labels,
# and priors below index into the same vector. A Fisher matrix F
# approximates the inverse parameter covariance from the derivatives
# of the data vector: F_ab = (d dv/d p_a)^T C^-1 (d dv/d p_b).
FISHER_PARAM_FID = np.array(
    [As_1e9, ns, H0, omegab, omegam, LSST_A1_1, LSST_A1_2,
     LSST_DZ_S1, LSST_DZ_S2, LSST_DZ_S3, LSST_DZ_S4, LSST_DZ_S5,
     LSST_M1, LSST_M2, LSST_M3, LSST_M4, LSST_M5], dtype="float64")

FISHER_PARAM_NAMES = [
    "As_1e9", "ns", "H0", "omegab", "omegam", "A1_1", "A1_2",
    "zshift_1", "zshift_2", "zshift_3", "zshift_4", "zshift_5",
    "M_1", "M_2", "M_3", "M_4", "M_5",
]

FISHER_PARAM_LABELS = [
    r"10^{9} A_s", r"n_s", r"H_0", r"\Omega_b", r"\Omega_m",
    r"A_\mathrm{1IA,LSST}^1", r"A_\mathrm{1IA,LSST}^2",
    r"\Delta z_\mathrm{s,LSST}^1", r"\Delta z_\mathrm{s,LSST}^2",
    r"\Delta z_\mathrm{s,LSST}^3", r"\Delta z_\mathrm{s,LSST}^4",
    r"\Delta z_\mathrm{s,LSST}^5",
    r"m_\mathrm{LSST}^1", r"m_\mathrm{LSST}^2", r"m_\mathrm{LSST}^3",
    r"m_\mathrm{LSST}^4", r"m_\mathrm{LSST}^5",
]

# flat priors clip the getdist contours of the unbounded parameters;
# {index: (min, max)}, the prior ranges of the example yaml files
FISHER_FLAT_PRIORS = {
    0: (1.0000000000000002, 3.5),
    1: (0.89, 1.04),
    2: (55.0, 84.99999999999999),
    3: (0.03, 0.07),
    4: (0.20000000000000004, 0.47499999999999987),
    5: (-5.0, 5.0),
    6: (-5.0, 5.0),
}

# Gaussian priors on the calibration nuisances, centered on the
# fiducial point of this project (index: (mean, sigma)); the widths
# are those of params_source.yaml (0.005 for the shear calibrations,
# 0.002 for the source photo-z shifts), whose priors are centered on 0
FISHER_GAUSSIAN_PRIORS = {
    12: (0.0191832, 0.005),
    13: (-0.0431752, 0.005),
    14: (-0.034961, 0.005),
    15: (-0.0158096, 0.005),
    16: (-0.0158096, 0.005),
    7: (0.0414632, 0.002),
    8: (0.00147332, 0.002),
    9: (0.0237035, 0.002),
    10: (-0.0773436, 0.002),
    11: (-8.67127e-05, 0.002),
}

# The dark-energy layout: the same 17 entries followed by w0 (index 17)
# and wa (index 18), the parameters of the equation of state
# w(a) = w0 + wa (1 - a). Appending them keeps every index above valid,
# so FISHER_GAUSSIAN_PRIORS and FISHER_FLAT_PRIORS serve both layouts.
# The fiducial is the cosmological constant, w0 = -1 and wa = 0, the
# point at which the 17-entry layout holds them fixed; wa = 0 makes its
# stencil step absolute (cnu.get_ddv uses h itself when |p0| <= 1e-12).
FISHER_W0WA_PARAM_FID = np.append(FISHER_PARAM_FID, [-1.0, 0.0])

FISHER_W0WA_PARAM_NAMES = FISHER_PARAM_NAMES + ["w0", "wa"]

FISHER_W0WA_PARAM_LABELS = FISHER_PARAM_LABELS + [r"w_0", r"w_a"]

# getdist samples for the Fisher contours come from this random
# generator, seeded with 0 and created once, at import: repeated plot
# calls draw successive samples from one reproducible stream, and
# re-importing the module restarts it
_FISHER_RNG = np.random.default_rng(0)


def fisher_fiducial_point(w0wa=False):
    """Return a fresh copy of the Fisher fiducial vector.

    Returns a copy so a notebook can shift entries for a forecast
    without editing the module's fiducial in place.

    Arguments:
      w0wa = False for the 17-entry layout (w0 = -1 and wa = 0 held fixed),
             True for the 19-entry layout that also varies w0 and wa.

    Returns:
      1D float64 array: 17 entries in the FISHER_PARAM_NAMES order, or
      19 in the FISHER_W0WA_PARAM_NAMES order.
    """
    if w0wa:
        return FISHER_W0WA_PARAM_FID.copy()
    return FISHER_PARAM_FID.copy()


def get_dv(
    param=None,         # 1D parameter vector in a get_dv layout; None = fiducial
    AccuracyBoost=1.0,  # accuracy multiplier, applied once (see docstring)
):
    """Return the masked cosmic-shear data vector at a flat parameter vector.

    The Fisher derivatives evaluate this at shifted copies of the
    fiducial vector. Two layouts are accepted, told apart by their
    length:
      - 17 entries (FISHER_PARAM_NAMES): w0wa is pinned to the
        cosmological constant, w0 = -1 and wa = 0; the forecasts of
        this layout do not open the dark-energy parameters;
      - 19 entries (FISHER_W0WA_PARAM_NAMES): the same 17 followed by
        w0 and wa, handed to CAMB as w = w0 and w0pwa = w0 + wa.
    At w0 = -1 and wa = 0 both layouts give the same vector, bit for
    bit. The project fiducial (w = w0 + wa = -1) is that same
    point. The probes in the vector are
    the ones init_cosmolike selected; the clustering state is not set
    here.

    Arguments:
      param         = 1D float array in one of the two layouts, or None for the
                      17-entry fiducial vector.
      AccuracyBoost = overall multiplier applied once to CosmoLike and its
                      input-table sampling; CLAccuracyBoost stays 1.0. CAMB
                      receives 1.05*(1 + (AccuracyBoost - 1)/3). Native
                      integration uses int(abs(3*(AccuracyBoost - 1))), and the
                      multipole-table cap (init_ntable_lmax, the largest
                      multipole of the Legendre sums that turn C_ell into
                      xi(theta)) is _CONFIG["lmax"] + 20000*(AccuracyBoost -
                      1). Inside fisher_accuracy, use 1: that scope supplies
                      the measured CAMB and native settings, including lmax and
                      the radial grid, directly.

    Returns:
      1D float64 array: the masked data vector (masked entries 0).

    Raises:
      ValueError when param has neither 17 nor 19 entries.
    """
    if param is None:
        param = FISHER_PARAM_FID
    if len(param) == len(FISHER_PARAM_NAMES):
        w0 = -1.0
        wa = 0.0
    elif len(param) == len(FISHER_W0WA_PARAM_NAMES):
        w0 = param[17]
        wa = param[18]
    else:
        raise ValueError(
            f"get_dv: param has {len(param)} entries; pass the "
            f"{len(FISHER_PARAM_NAMES)}-entry layout of FISHER_PARAM_NAMES "
            f"or the {len(FISHER_W0WA_PARAM_NAMES)}-entry layout of "
            "FISHER_W0WA_PARAM_NAMES",
        )
    A1 = [param[5], param[6], 0, 0, 0]
    shear_photoz_bias = [param[7], param[8], param[9], param[10],
                         param[11]]
    M = [param[12], param[13], param[14], param[15], param[16]]
    _set_state(
        param[4],
        param[3],
        param[2],
        param[1],
        param[0],
        w0,
        w0 + wa,
        AccuracyBoost=AccuracyBoost,
        kmax=10.0,
        k_per_logint=10,
        CAMBAccuracyBoost=1.05,
        CLAccuracyBoost=1.0,
        CLIntegrationAccuracy=0,
        non_linear_emul=_CONFIG["non_linear_emul"],
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2_FID,
        BTA=BTA_FID,
    )
    # A stencil must not change its stopping multipole between points.
    # Restore configured bases, not the accuracy-scaled getter values.
    with nonlimber_derivative_mode(
        interface=ci,
        production_gg=0.0 if _FISHER_ACCURACY else _CONFIG["nonlimber_tolerance_gg"],
        production_gs=0.0 if _FISHER_ACCURACY else _CONFIG["nonlimber_tolerance_gs"],
    ):
        return np.array(ci.compute_data_vector_masked(), dtype=np.float64)


def get_ddv(
    index=0,            # position of the varied parameter in the CV layout
    h=0.02,             # relative derivative step (absolute when the fiducial is 0)
    CV=None,            # fiducial parameter vector; None = FISHER_PARAM_FID
    AccuracyBoost=1.0,  # forwarded to get_dv
):
    """Return the derivative of get_dv along one parameter (cnu.get_ddv).

    Five-point finite-difference stencil: four get_dv evaluations at
    relative steps +-h and +-2h around CV.

    Arguments:
      index         = position of the parameter in the layout of CV
                      (FISHER_PARAM_NAMES or FISHER_W0WA_PARAM_NAMES).
      h             = relative step (0.02 = 2%; absolute when the fiducial is
                      0).
      CV            = fiducial vector of either get_dv layout, or None for
                      FISHER_PARAM_FID.
      AccuracyBoost = forwarded to get_dv.

    Returns:
      1D array: d(data vector)/d(parameter), the data-vector length.
    """
    if CV is None:
        CV = FISHER_PARAM_FID
    if _FISHER_ACCURACY is not None and FISHER_PARAM_NAMES.index("zshift_5") == index:
        # get_ddv takes a relative step for a nonzero fiducial. This bin
        # uses the absolute photo-z step recorded by the convergence check.
        step = _FISHER_ACCURACY["source_bin5_absolute_step"]
        h = step if np.isclose(CV[index], 0.0, atol=1e-12) else step / abs(CV[index])
    return cnu.get_ddv(
        get_dv,
        index=index,
        h=h,
        CV=CV,
        AccuracyBoost=AccuracyBoost,
    )


def get_Fisher(
    CV=None,            # fiducial parameter vector; None = FISHER_PARAM_FID
    h=0.02,             # relative derivative step (absolute when the fiducial is 0)
    AccuracyBoost=3.1,  # forwarded to every data-vector evaluation
    ddv=None,           # derivative function; None = get_ddv
    priors=None,        # {index: (mean, sigma)}; None = defaults
    invcov=None,        # inverse covariance; None = the loaded one
):
    """Return the Fisher matrix from the 5-point-stencil derivatives.

    Thin binding of cnu.get_Fisher to this project's data vector,
    priors, and masked inverse covariance (fetched from the
    interface when not passed, so init_cosmolike with data must
    have run). F = D^T C^-1 D, with one derivative column of D per
    parameter, plus the Gaussian priors on the diagonal.

    Arguments:
      CV            = fiducial vector of either get_dv layout, or None for
                      FISHER_PARAM_FID.
      h             = relative step of the derivatives.
      AccuracyBoost = forwarded to every data-vector evaluation (see get_dv).
                      Use 1 within fisher_accuracy; the numerical controls are
                      already supplied by the measured setting.
      ddv           = derivative function, or None for get_ddv.
      priors        = {index: (mean, sigma)}, or None for
                      FISHER_GAUSSIAN_PRIORS (indices 7-16, valid in both
                      layouts).
      invcov        = inverse covariance (n_data, n_data), or None for the
                      masked one loaded by init_cosmolike.

    Returns:
      2D array (len(CV), len(CV)): (17, 17) in the FISHER_PARAM_NAMES
      order for the default CV, (19, 19) in the FISHER_W0WA_PARAM_NAMES
      order for fisher_fiducial_point(w0wa=True).
    """
    if _FISHER_ACCURACY is not None and 1.0 != AccuracyBoost:
        raise ValueError("Use AccuracyBoost=1 inside fisher_accuracy.")
    if CV is None:
        CV = FISHER_PARAM_FID
    if ddv is None:
        ddv = get_ddv
    if priors is None:
        priors = FISHER_GAUSSIAN_PRIORS
    if invcov is None:
        invcov = ci.get_inv_cov_masked()
    return cnu.get_Fisher(
        ddv,
        CV=CV,
        h=h,
        AccuracyBoost=AccuracyBoost,
        priors=priors,
        invcov=invcov,
    )


def get_ddv_dkit(
    index=0,                        # position of the varied parameter in the CV layout
    CV=None,                        # fiducial parameter vector; None = FISHER_PARAM_FID
    AccuracyBoost=1.0,              # forwarded to get_dv
    min_samples=7,                  # derivkit: minimum number of fitted points
    fallback_mode="poly_at_floor",  # derivkit: strategy when the fit is rejected
):
    """Return the derivative of get_dv via derivkit (cnu.get_ddv_dkit).

    derivkit fits a straight line through samples near the fiducial
    point. Its steps can be too small for a parameter whose fiducial is
    zero; see cnu.get_ddv_dkit before using such a derivative.

    Arguments:
      index         = position of the parameter in the FISHER_PARAM_NAMES
                      order.
      CV            = fiducial vector, or None for FISHER_PARAM_FID.
      AccuracyBoost = forwarded to get_dv.
      min_samples, fallback_mode = derivkit settings (minimum number of fitted
          points; the strategy when the fit is rejected).

    Returns:
      1D array: d(data vector)/d(parameter).
    """
    if CV is None:
        CV = FISHER_PARAM_FID
    return cnu.get_ddv_dkit(
        get_dv,
        index=index,
        CV=CV,
        AccuracyBoost=AccuracyBoost,
        min_samples=min_samples,
        fallback_mode=fallback_mode,
    )


def get_Fisher2(
    CV=None,                        # fiducial parameter vector; None = FISHER_PARAM_FID
    AccuracyBoost=3.0,              # forwarded to every data-vector evaluation
    priors=None,                    # {index: (mean, sigma)}; None = defaults
    invcov=None,                    # inverse covariance; None = the loaded one
    min_samples=7,                  # derivkit: minimum fitted points (get_ddv_dkit)
    fallback_mode="poly_at_floor",  # derivkit: rejected-fit strategy (get_ddv_dkit)
):
    """Return the Fisher matrix from the derivkit derivatives (cnu.get_Fisher2).

    Arguments:
      as get_Fisher, with min_samples and fallback_mode forwarded to
      get_ddv_dkit.

    Returns:
      2D array (len(CV), len(CV)): (17, 17), in the FISHER_PARAM_NAMES
      order, for the default CV.
    """
    if CV is None:
        CV = FISHER_PARAM_FID
    if priors is None:
        priors = FISHER_GAUSSIAN_PRIORS
    if invcov is None:
        invcov = ci.get_inv_cov_masked()
    return cnu.get_Fisher2(
        get_dv,
        CV=CV,
        AccuracyBoost=AccuracyBoost,
        priors=priors,
        invcov=invcov,
        min_samples=min_samples,
        fallback_mode=fallback_mode,
    )


def plot_Fisher(
    F,                 # Fisher matrix, or a list of them
    mu,                # fiducial vector (the Gaussian mean), full length
    F2=None,           # second Fisher matrix (or list), drawn after F; or None
    root=None,         # getdist chain root to overlay, or None
    select=None,       # parameter indices to show; None = all
    labels=None,       # LaTeX labels; None = FISHER_PARAM_LABELS
    names=None,        # getdist names; None = FISHER_PARAM_NAMES
    filled=True,       # True fills the 2D contours
    flat_priors=None,  # {position in select: (min, max)}; None = defaults
    chain_names=None,  # legend labels, one per drawn set, or None
):
    """Draw the Fisher contour triangle via getdist (cnu.plot_Fisher).

    Each Fisher matrix becomes a cloud of samples from the Gaussian with
    mean mu and covariance F^-1 (drawn with _FISHER_RNG), cut to the
    flat-prior boxes and plotted by getdist; an MCMC chain named by root
    can be overlaid.

    Arguments:
      F, F2         = Fisher matrix, or a list of them (F2 drawn after F).
      mu            = fiducial vector (the Gaussian mean), full length.
      root          = getdist chain root to overlay, or None.
      select        = parameter indices to show, or None for all.
      labels, names = LaTeX labels and getdist names, or None for
                      FISHER_PARAM_LABELS and FISHER_PARAM_NAMES.
      filled        = True fills the 2D contours.
      flat_priors   = {position in select: (min, max)}, or None for
                      FISHER_FLAT_PRIORS, whose keys match the full indices
                      only when select is None or keeps parameters 0 to 6
                      first.
      chain_names   = legend labels, one per drawn set, or None.

    Returns:
      the getdist subplot plotter holding the figure; nothing is saved.
    """
    if labels is None:
        labels = FISHER_PARAM_LABELS
    if names is None:
        names = FISHER_PARAM_NAMES
    if flat_priors is None:
        flat_priors = FISHER_FLAT_PRIORS
    return cnu.plot_Fisher(
        F,
        mu,
        F2=F2,
        root=root,
        select=select,
        labels=labels,
        names=names,
        filled=filled,
        flat_priors=flat_priors,
        chain_names=chain_names,
        rng=_FISHER_RNG,
    )


# ----------------------------------------------------------------------
# Baryonic feedback via the bfmt theory block
# ----------------------------------------------------------------------
def get_baryon_suppression(
    theory_options,  # bfmt options dict, e.g. {"baryon_model": 2}
    point,           # {name: value} of the feedback parameters
    z_grid,          # redshifts of the evaluation grid
    log10k_grid,     # log10 of the wavenumbers, k in [1/Mpc]
):
    """Return the suppression S(k, z) of the bfmt theory block on a grid.

    S = P(k) with baryonic feedback / P(k) without it. Builds a minimal
    Cobaya model (CAMB + bfmt + the likelihood "one", which returns
    ln L = 0 and only makes the model complete), requests the
    baryon_suppression product at the given grid (k in 1/Mpc, as the
    Cosmolike likelihoods send it; the block converts to h/Mpc
    internally), evaluates it at this module's fiducial cosmology, and
    returns {z: S array over k}.

    Arguments:
      theory_options = bfmt options dict, e.g. {"baryon_model": 2}.
      point          = {parameter name: value} for the method's feedback
                       parameters, fixed in the model.
      z_grid         = redshifts of the evaluation grid.
      log10k_grid    = log10 of the wavenumbers, read as k in 1/Mpc.

    Returns:
      {z: 1D S array over k}, one entry per z_grid value.
    """
    from cobaya.model import get_model
    # Cobaya model description: CAMB at this module's fiducial
    # cosmology (tau = 0.0543, a Planck 2018 value, only completes
    # CAMB's input; omch2 subtracts the massive-neutrino density),
    # bfmt with the caller's options and feedback parameters, and
    # debug = 50 (logging.CRITICAL: only critical messages print)
    info = {
        "likelihood": {"one": None},
        "theory": {
            # no "path" for camb: the session already imported it,
            # and cobaya accepts the loaded module as is
            "camb": {"extra_args": {"AccuracyBoost": 1.05,
                                    "k_per_logint": 10,
                                    "kmax": 10,
                                    "halofit_version": "mead2020",
                                    "num_massive_neutrinos": 1,
                                    "nnu": 3.046,
                                    "standard_neutrino_neff": 3.046,
                                    "dark_energy_model": "ppf"}},
            "bfmt": dict(
                {"python_path": os.environ["ROOTDIR"]
                 + "/external_modules/code/baryon_suppression"},
                **theory_options,
            ),
        },
        "params": dict(
            {
 "As": {"value": As_1e9*1e-9},
 "ns": ns, "H0": H0, "mnu": mnu, "tau": 0.0543,
 "w": w,
 "ombh2": omegab*(H0/100)**2,
 "omch2": (omegam-omegab)*(H0/100)**2
          - (mnu*(3.046/3)**0.75)/94.0708,
 "omegam": {"derived": True, "latex": r"\Omega_m"},
},
            **point,
        ),
        "debug": 50,
    }
    model = get_model(info)
    model.add_requirements(
        {"baryon_suppression": {
"z": z_grid, "k": np.power(10.0, log10k_grid)}},
    )
    # every parameter is fixed, so the point to evaluate is the empty
    # dictionary; the call runs CAMB and bfmt once
    model.logposterior({})
    return model.provider.get_baryon_suppression()


def compute_probes(
    sup=None,  # baryon suppression on the CAMB grid, or None
    ell=None,  # multipoles of the harmonic spectra; None = default
):
    """Compute the fiducial 3x2pt statistics, data vector and chi2.

    Returns C_ss, C_gs, xi_+-, gamma_t, the masked data vector and its
    chi2 at this module's fiducial point, with optional baryonic
    suppression folded into the nonlinear power. Requires
    init_cosmolike(CLprobe="3x2pt", with_data=True). sup = None computes
    the dark-matter-only prediction; otherwise sup is the {z: S array}
    dictionary from get_baryon_suppression, applied the way the
    Cosmolike likelihoods apply it: lnPNL[i :: len(z_grid)] += ln S(z_i).

    Arguments:
      sup = suppression dictionary on the CAMB interpolation grid (one entry
            per z of z_grid, each an array over the k of log10k_grid), or None.
      ell = multipoles of the returned harmonic spectra, or None for
            np.arange(25, 3000, 15).

    Returns:
      dict with ell, C_ss (the EE spectra), C_gs, theta [arcmin], xip,
      xim, gammat, dv, chi2, and the interpolation grids z_grid and
      log10k_grid (log10 of k in 1/Mpc, the unit get_baryon_suppression
      takes; the notebooks feed both grids to that function).
    """
    if ell is None:
        ell = np.arange(
            25.,
            3000.,
            15.,
        )
    (
        log10k_interp_2D,
        z_interp_2D,
        lnPL,
        lnPNL,
        G_growth,
        z_growth,
        z_interp_1D,
        chi,
        omegan2,
        lnPL_cb,
    ) = cnu.get_camb_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        mnu=mnu,
        kmax=10.0,
        k_per_logint=10,
        CAMBAccuracyBoost=1.05,
        non_linear_emul=_CONFIG["non_linear_emul"],
        camb_grid_reference_boost=1.05,
    )
    # a private copy of ln P_nonlinear, modified in place below
    lnPNL = np.array(lnPNL, copy=True)
    if sup is not None:
        for i, z_val in enumerate(z_interp_2D):
            # every k row of redshift z_i sits at stride len(z) in
            # the flattened table, the layout set_cosmology expects;
            # sup[z_val] looks the redshift up by exact float equality,
            # which holds when sup was computed on this same z_grid
            lnPNL[i :: len(z_interp_2D)] += np.log(sup[z_val])
    ci.init_ntable_lmax(int(_CONFIG["lmax"]))
    ci.init_photoz_histogram_akima(
        enabled=int(_CONFIG["photoz_histogram_akima"]),
        preparation_factor=int(_CONFIG["photoz_histogram_akima_factor"]),
    )
    ci.init_photoz_conventions(
        int(_CONFIG["photoz_interpolation_type"]),
        int(_CONFIG["photoz_zmid_convention"]),
    )
    cnu.set_notebook_accuracy(
        ci,
        accuracy_boost=1.0,
        integration_accuracy=0,
        internal_accuracyboost=_CONFIG["internal_accuracyboost"],
    )
    if _DATA_BINNING is not None:
        ci.init_binning(
            ntheta_bins=_DATA_BINNING[0],
            theta_min_arcmin=_DATA_BINNING[1],
            theta_max_arcmin=_DATA_BINNING[2],
        )
    ci.set_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        log10k_2D=log10k_interp_2D,
        z_2D=z_interp_2D,
        lnP_linear=lnPL,
        lnP_nonlinear=lnPNL,
        G=G_growth,
        z_G=z_growth,
        z_1D=z_interp_1D,
        chi=chi,
        omegan2=omegan2,
        lnP_linear_cb=lnPL_cb,
    )
    ci.set_nuisance_shear_calib(M=M_FID)
    ci.set_nuisance_shear_photoz(bias=SHEAR_PHOTOZ_FID)
    ci.set_nuisance_clustering_photoz(bias=LENS_PHOTOZ_FID)
    ci.set_nuisance_ia(
        A1=A1_FID,
        A2=A2_FID,
        B_TA=BTA_FID,
    )
    ci.set_nuisance_bias(
        B1=B1_FID,
        B2=ZEROS5,
        B_MAG=ZEROS5,
        B3nl=ZEROS5,
        BK=ZEROS5,
    )
    ci.set_point_mass(PMV=PM_FID)
    ci.reset_bary_struct()
    # tmp = the BB spectra, not returned
    (C_ss, tmp) = ci.C_ss_tomo_limber(l=ell)
    C_gs = ci.C_gs_tomo_limber(l=ell)
    (xip, xim) = ci.xi_pm_tomo()
    gt = ci.w_gammat_tomo()
    theta = ci.get_binning_real_space()
    dv = np.array(ci.compute_data_vector_masked())
    chi2 = ci.compute_chi2(dv)
    return {"ell": ell, "C_ss": C_ss, "C_gs": C_gs,
            "theta": theta, "xip": xip, "xim": xim, "gammat": gt,
            "dv": dv, "chi2": chi2,
            "z_grid": z_interp_2D,
            # get_baryon_suppression takes k in 1/Mpc, but the CAMB helper
            # returns this grid in h/Mpc: convert here, at the one place
            # that links the two, so S(k) is evaluated at the physical k.
            "log10k_grid": log10k_interp_2D + np.log10(H0/100.0)}
