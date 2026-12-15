"""Model forms and the protocol they satisfy."""

from surreax.forms.affine import Affine
from surreax.forms.difference_max_affine import (
    DifferenceOfMaxAffine,
    DifferenceOfMaxAffineForm,
    fit_difference_max_affine,
)
from surreax.forms.grid import Grid
from surreax.forms.max_affine import MaxAffine, MaxAffineForm, fit_max_affine
from surreax.forms.network import Network, NetworkForm, fit_network, parameter_count
from surreax.forms.polynomial import ChebyshevPolynomial
from surreax.forms.protocol import Form, LinearForm
from surreax.forms.relu_network import (
    ConvexNetwork,
    ConvexNetworkForm,
    ReluNetwork,
    ReluNetworkForm,
    fit_convex_network,
    fit_relu_network,
)

__all__ = [
    "Affine",
    "ChebyshevPolynomial",
    "ConvexNetwork",
    "ConvexNetworkForm",
    "DifferenceOfMaxAffine",
    "DifferenceOfMaxAffineForm",
    "Form",
    "Grid",
    "LinearForm",
    "MaxAffine",
    "MaxAffineForm",
    "Network",
    "NetworkForm",
    "ReluNetwork",
    "ReluNetworkForm",
    "fit_convex_network",
    "fit_difference_max_affine",
    "fit_max_affine",
    "fit_network",
    "fit_relu_network",
    "parameter_count",
]
