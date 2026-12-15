"""LSST Y1 inputs for the shared survey test drivers."""

SETTINGS = {
    "covariance": {
        "adapter": "lsst_y1_covariance",
        "source": "EXAMPLE_EVALUATE_COVARIANCE.yaml",
        "joint": False,
        "matched_derivatives": True,
        "cluster_precision": False,
        "highest": (3, 5, 1, 3, 75),
    },
    "redshift_physical_covariance": True,
}
