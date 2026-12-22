import numpy as np
import pytest

from hsnf.integer_system import (
    solve_frobenius_congruent,
    solve_integer_linear_system,
    solve_modular_integer_linear_system,
)


def is_integral(x) -> bool:
    # np.remainder(-5 - 1e-15, 1) is close to 1, not 0
    return np.allclose(x, np.around(x))


def test_frobenius_congruent():
    A = np.array([[6, 4, 10], [-1, 1, -5]])
    b = np.array([4, 11])
    basis_Z, basis_R, x_special = solve_frobenius_congruent(A, b)

    assert is_integral(A @ x_special - b)
    assert is_integral(basis_Z @ A.T)
    assert np.allclose(basis_R @ A.T, 0)


@pytest.mark.parametrize(
    "A,b",
    [
        (np.array([[6, 4, 10], [-1, 1, -5]]), np.array([4, 11])),
        (np.array([[1, 1, 0]]), np.array([2])),
    ],
)
def test_integer_linear_system(A, b):
    basis, x_special = solve_integer_linear_system(A, b)

    assert np.allclose(A @ x_special, b)
    assert np.allclose(basis @ A.T, 0)


def test_modular_integer_linear_system():
    # Example adapted from https://math.stackexchange.com/questions/2556129/how-to-solve-a-system-of-linear-equations-modulo-n
    A = np.array([[4, -10], [7, 2]])
    b = np.array([8, 5])
    q = 20
    basis, x_special = solve_modular_integer_linear_system(A, b, q)
    # The solutions are [7, 8] + n * [0, 10], so any of them may be returned as x_special
    assert np.all(np.mod(A @ x_special - b, q) == 0)
    assert np.allclose(basis, np.array([[0, 10]]))
