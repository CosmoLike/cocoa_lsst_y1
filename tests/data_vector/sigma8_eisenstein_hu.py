"""Approximate linear sigma8 from the Eisenstein & Hu (1998) transfer function.

The test-point figures shade where sigma8 leaves the window
0.6 <= sigma8 <= 1 of the broad draws; CAMB on a grid in every panel would
take hours, so they use this approximation. sigma8 is the rms linear
density contrast at z = 0 in a sphere of 8 Mpc/h, from

    Delta^2(k) = (4/25) A_s (k/k_p)^(n_s - 1) (c k/H_0)^4 T(k)^2 D(1)^2 / Omega_m^2,

with T(k) the no-wiggle Eisenstein & Hu (1998) transfer function
(astro-ph/9709112, Section 4.2; emulmps numerical_linear) and D the growth
factor of a flat w0waCDM background. Units: the integration grid k is in
h/Mpc, while the pivot k_p = 0.05 is in 1/Mpc, so the code writes the tilt
factor as (k h / k_p); c k/H_0 is dimensionless, computed as k * C_HUBBLE
with C_HUBBLE = c/(100 km/s/Mpc) in Mpc/h. Neutrinos count as cold matter and
the growth has no radiation; SIGMA8_CAMB_RATIO can absorb both.
"""

import os
import sys

import numpy as np

# Cocoa/ is four folders above the folder of this file
# (projects/lsst_y1/tests/data_vector).
_COCOA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_EMULMPS_NUMERICAL = os.path.join(_COCOA, "external_modules", "code", "emulators",
                                  "emultrf", "emulmps", "emulmps_emul", "numerical")
if _EMULMPS_NUMERICAL not in sys.path:
    sys.path.insert(0, _EMULMPS_NUMERICAL)
from numerical_linear import eisenstein_hu_transfer

# The speed of light divided by 100 km/s/Mpc, in Mpc/h. With k in h/Mpc,
# the dimensionless c k/H_0 of the docstring formula is k * C_HUBBLE.
C_HUBBLE = 2997.92458

# The pivot scale of A_s, in 1/Mpc (not h/Mpc): the code converts the
# grid k to 1/Mpc, k * h, before dividing by it.
K_PIVOT = 0.05

# The window of the E5 broad draws.
SIGMA8_WINDOW = (0.6, 1.0)

# The check against CAMB. At the fiducial cosmology of the examples
# (Omega_m = 0.3, 10^9 A_s = 2.1, n_s = 0.96605, H_0 = 67.32,
# Omega_b = 0.0495, w0 = -1, wa = 0, one massive neutrino of 0.06 eV):
#   - CAMB 1.6.7 gives sigma8 = 0.7795 (0.7942 with massless neutrinos);
#   - this module gives 0.8028, so CAMB / Eisenstein-Hu - 1 = -2.9%.
# The neutrinos make about 1.8% of the difference. The difference stays
# between -2.4% and -3.0% at six other points (Omega_m 0.22 to 0.4,
# w0 -1.3 to -0.6, wa -0.8 to 0). The draws cut on CAMB's sigma8, so the
# shading uses the fiducial ratio CAMB / Eisenstein-Hu = 0.7795 / 0.8028
# = 0.971; with it every checked point agrees with CAMB within 0.6%.
SIGMA8_CAMB_RATIO = 0.971


def growth_today(omegam, w0, wa, steps=600, a_start=1.0e-3):
    """Return the linear growth factor D(a = 1), with D = a in matter domination.

    Solves D'' + (2 + dln H/dx) D' - (3/2) Omega_m(a) D = 0 in x = ln a for a
    flat w0waCDM background, from D = D' = a at a = 10^-3, with fourth-order
    Runge-Kutta on a uniform grid, every cosmology at once.

    Arguments:
      omegam, w0, wa = arrays of one shape (or scalars).
      steps          = number of Runge-Kutta steps.

    Returns:
      D(1), an array of the broadcast shape.
    """
    omegam, w0, wa = np.broadcast_arrays(np.asarray(omegam, dtype=float),
                                         np.asarray(w0, dtype=float),
                                         np.asarray(wa, dtype=float))

    def rates(x, growth, slope):
        """Return dD/dx and dD'/dx at x = ln a."""
        a = np.exp(x)
        matter = omegam * a ** -3
        dark = (1.0 - omegam) * a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a))
        hubble2 = matter + dark
        # dln H/dx = (1/2) dln H^2/dx; d(dark)/dx = dark * (-3(1 + w0 + wa) + 3 wa a)
        dlnh = 0.5 * (-3.0 * matter + dark * (-3.0 * (1.0 + w0 + wa) + 3.0 * wa * a)) / hubble2
        return slope, -(2.0 + dlnh) * slope + 1.5 * (matter / hubble2) * growth

    # Step 1: the start in matter domination.
    x = np.log(a_start)
    h = -x / steps
    growth = np.full(omegam.shape, a_start)
    slope = np.full(omegam.shape, a_start)

    # Step 2: the Runge-Kutta steps up to a = 1.
    for _ in range(steps):
        k1 = rates(x, growth, slope)
        k2 = rates(x + 0.5 * h, growth + 0.5 * h * k1[0], slope + 0.5 * h * k1[1])
        k3 = rates(x + 0.5 * h, growth + 0.5 * h * k2[0], slope + 0.5 * h * k2[1])
        k4 = rates(x + h, growth + h * k3[0], slope + h * k3[1])
        growth = growth + h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
        slope = slope + h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
        x = x + h
    return growth


def sigma8(as_1e9, ns, H0, omegab, omegam, w0=-1.0, wa=0.0, calibrated=True):
    """Return the approximate linear sigma8 at z = 0.

    Arguments (arrays of one shape, or scalars):
      as_1e9 = 10^9 A_s; ns = n_s; H0 in km/s/Mpc; omegab = Omega_b;
      omegam = Omega_m (cold matter plus neutrinos); w0, wa = the CPL
      dark-energy parameters.
      calibrated = True multiplies by SIGMA8_CAMB_RATIO.

    Returns:
      sigma8, an array of the broadcast shape.
    """
    as_1e9, ns, H0, omegab, omegam, w0, wa = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (as_1e9, ns, H0, omegab, omegam, w0, wa)))
    shape = as_1e9.shape
    h = (H0 / 100.0).reshape(-1, 1)

    # Step 1: a uniform grid in ln k [h/Mpc]; the sphere's window has
    # fallen by many orders of magnitude at its upper end.
    lnk = np.linspace(np.log(1.0e-4), np.log(1.0e2), 800)
    k = np.exp(lnk)[None, :]

    # Step 2: the dimensionless linear power at z = 0, D(1) from the growth equation.
    om = omegam.reshape(-1, 1)
    transfer = eisenstein_hu_transfer(k, om, omegab.reshape(-1, 1), h)
    growth = growth_today(omegam, w0, wa).reshape(-1, 1)
    power = (4.0 / 25.0) * 1.0e-9 * as_1e9.reshape(-1, 1) \
        * (k * h / K_PIVOT) ** (ns.reshape(-1, 1) - 1.0) \
        * (k * C_HUBBLE) ** 4 * transfer ** 2 * growth ** 2 / om ** 2

    # Step 3: the top-hat window of radius 8 Mpc/h and the ln k integral
    # (trapezoid rule on the uniform grid).
    kr = 8.0 * k
    window = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / kr ** 3
    integrand = power * window ** 2
    variance = (lnk[1] - lnk[0]) * (integrand.sum(axis=1)
                                    - 0.5 * (integrand[:, 0] + integrand[:, -1]))
    result = np.sqrt(variance).reshape(shape)
    return result * SIGMA8_CAMB_RATIO if calibrated else result
