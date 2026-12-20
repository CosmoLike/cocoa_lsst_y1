"""Nautilus nested sampling of the LSST-Y1 cosmic-shear posterior (lsst_y1.cosmic_shear, NLA) with the emulated data vector (use_emulator: 1).

This file only binds the shared driver run() of
cosmolike_core/cocoa_hybrid_sampling.py to this project in its general mode
(hybrid=False: the yaml's own theory, here the emulator, is kept); the
driver's docstring explains every option. The model, its priors and its
fiducial point are in EXAMPLE_EMUL_NAUTILUS1.yaml. Nautilus samples each
parameter's own prior (Gaussian or flat); extra prior factors of the yaml
enter the likelihood once, and the evidence is the ordinary one.

From the Cocoa/ folder, with Cocoa activated (start_cocoa.sh), check the
setup without sampling:

    python ./projects/lsst_y1/mcmc/EXAMPLE_EMUL_NAUTILUS1.py --check

and run under MPI (the project README lists the full commands):

    mpirun -n 5 --oversubscribe python ./projects/lsst_y1/mcmc/EXAMPLE_EMUL_NAUTILUS1.py

Writes chains/EXAMPLE_EMUL_NAUTILUS1.1.txt (weight, -log likelihood, the
sampled parameters), .paramnames, the run record EXAMPLE_EMUL_NAUTILUS1.yaml
and the checkpoint; an existing result is never overwritten (--outroot
picks a new name).

Warning: the data-vector emulator was trained on CAMB takahashi halofit
vectors; the project's CAMB and EMUL2 examples and synthetic data use
mead2020, so chains are not comparable to them at accuracy-test precision.
"""

from pathlib import Path
import sys

# project = the lsst_y1 folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is mcmc/,
# parents[1] is lsst_y1/). core = the cosmolike_core checkout, which
# holds cocoa_hybrid_sampling.py and goes first on the import path
project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# __name__ is "__main__" only when this file runs as a script
if "__main__" == __name__:

    # The driver's default names are EXAMPLE_NAUTILUS1.yaml and chains/EXAMPLE_NAUTILUS1;
    # this example reads EXAMPLE_EMUL_NAUTILUS1.yaml and writes under that name,
    # unless --input or --outroot say otherwise.
    if not any(arg == "--input" or arg.startswith("--input=")
               for arg in sys.argv[1:]):
        sys.argv += ["--input", str(project/"mcmc"/"EXAMPLE_EMUL_NAUTILUS1.yaml")]
    if not any(arg == "--outroot" or arg.startswith("--outroot=")
               for arg in sys.argv[1:]):
        sys.argv += ["--outroot", "EXAMPLE_EMUL_NAUTILUS1"]

    run(
        mode="nautilus",
        project=project,
        example=1,
        hybrid=False,
    )
