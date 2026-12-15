"""The `LinearForm` protocol and the `Form` union that groups the built-in forms."""

from surreax.forms import Affine, ChebyshevPolynomial
from surreax.forms.protocol import Form, LinearForm


def test_linear_forms_are_members_of_the_form_union() -> None:
    """The forms with a feature map satisfy `LinearForm` and belong to `Form`."""
    assert isinstance(Affine(), LinearForm)
    assert isinstance(ChebyshevPolynomial(degree=2), LinearForm)
    assert isinstance(Affine(), Form)
    assert isinstance(ChebyshevPolynomial(degree=2), Form)
