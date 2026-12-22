# Copyright (c) 2019 Kohei Shinohara
# Distributed under the terms of the MIT License.
import warnings

import numpy as np

from hsnf.utils import NDArrayInt


class ZmoduleHomomorphism:
    """
    homomorphism between Z-modules

    Parameters
    ----------
    A: array, (m, n)
        matrix representation of homomorhism: Z^m -> Z^n
    basis_from: array, (m, )
        basis of Z^m
    basis_to: array, (n, )
        basis of Z^n
    """

    def __init__(self, A, basis_from, basis_to):
        if A.dtype not in [np.int32, np.int64]:
            warnings.warn("Decomposed matrix should be integer.", stacklevel=2)

        self._A = A
        self._basis_from = basis_from
        self._basis_to = basis_to

    @property
    def num_row(self):
        return self._A.shape[0]

    @property
    def num_column(self):
        return self._A.shape[1]

    def smith_normal_form(self):
        """
        calculate Smith normal form

        Row-style and column-style Hermite normal forms are taken alternately until the matrix
        becomes diagonal.

        Returns
        -------
        D: array, (m, n)
        L: array, (m, m)
        R: array, (n, n)
            D = np.dot(L, np.dot(M, R))
            L, R are unimodular.
        """
        D = self._A.astype(object)
        L = self._basis_from.astype(object)
        R = self._basis_to.astype(object)

        while True:
            D, U = _lll_hermite_normal_form(D)
            L = np.dot(U, L)
            D_T, V_T = _lll_hermite_normal_form(D.T)
            D = D_T.T
            R = np.dot(R, V_T.T)

            if np.count_nonzero(D) != np.count_nonzero(np.diagonal(D)):
                continue

            i = _find_indivisible(np.diagonal(D))
            if i is None:
                return _to_fixed_width(D), _to_fixed_width(L), _to_fixed_width(R)
            # The next row-style HNF replaces D[i, i] with gcd(D[i, i], D[i + 1, i + 1])
            D[:, i] += D[:, i + 1]
            R[:, i] += R[:, i + 1]

    def hermite_normal_form(self):
        """
        calculate row-style Hermite normal form

        Returns
        -------
        H: array, (m, n)
            Hermite normal form of M, upper-triangular integer matrix
        L: array, (m, m)
            unimodular matrix s.t. H = np.dot(L, M)
        """
        H, U = _lll_hermite_normal_form(self._A.astype(object))
        L = np.dot(U, self._basis_from.astype(object))
        return _to_fixed_width(H), _to_fixed_width(L)

    @classmethod
    def _standard_basis(cls, n):
        return np.eye(n, dtype=int)

    @classmethod
    def with_standard_basis(cls, A):
        """
        create homomorhism with regard A as a matrix representation with standard basis

        Parameters
        ----------
        A: array, (m, n)
            matrix representation of homomorhism: Z^m -> Z^n
        """
        A = np.array(A, dtype=int)
        if A.ndim != 2:
            raise ValueError("matrix representation must be 2d")

        m, n = A.shape
        basis_from = cls._standard_basis(m)
        basis_to = cls._standard_basis(n)

        return cls(A, basis_from, basis_to)


def smith_normal_form(M: NDArrayInt) -> tuple[NDArrayInt, NDArrayInt, NDArrayInt]:
    """
    Calculate Smith normal form of integer matrix `M`.
    Returned matrices `(D, L, R)` satisfy ``D = np.dot(L, np.dot(M, R))``.

    Parameters
    ----------
    M: array, (m, n)
        Integer matrix

    Returns
    -------
    D: array, (m, n)
        Smith normal form of `M`
    L: array, (m, m)
        Unimodular matrix
    R: array, (n, n)
        Unimodular matrix

    Raises
    ------
    OverflowError
        If an element of the returned matrices does not fit in the integer type of NumPy
    """
    zmh = ZmoduleHomomorphism.with_standard_basis(M)
    return zmh.smith_normal_form()


def row_style_hermite_normal_form(M: NDArrayInt) -> tuple[NDArrayInt, NDArrayInt]:
    """
    Calculate row-style Hermite normal form of `M`.
    Returned matrices `(H, L)` satisfy ``H = np.dot(L, M)``.

    Parameters
    ----------
    M: array, (m, n)
        Integer matrix

    Returns
    -------
    H: array, (m, n)
        Hermite normal form of M, upper-triangular integer matrix
    L: array, (m, m)
        Unimodular matrix

    Raises
    ------
    OverflowError
        If an element of the returned matrices does not fit in the integer type of NumPy
    """
    zmh = ZmoduleHomomorphism.with_standard_basis(M)
    return zmh.hermite_normal_form()


def column_style_hermite_normal_form(M: NDArrayInt) -> tuple[NDArrayInt, NDArrayInt]:
    """
    Calculate column-style Hermite normal form of `M`
    Returned matrices `(H, R)` satisfy ``H = np.dot(M, R)``

    Parameters
    ----------
    M: array, (m, n)
        Integer matrix

    Returns
    -------
    H: array, (m, n)
        Hermite normal form of M, lower-triangular integer matrix
    R: array, (n, n)
        Unimodular matrix

    Raises
    ------
    OverflowError
        If an element of the returned matrices does not fit in the integer type of NumPy
    """
    zmh = ZmoduleHomomorphism.with_standard_basis(M.T)
    H_T, R_T = zmh.hermite_normal_form()
    H = H_T.T
    R = R_T.T
    return H, R


def _lll_hermite_normal_form(A):
    """
    calculate row-style Hermite normal form while keeping the transformation matrix small

    This is the LLL-based algorithm (Algorithm 4) of G. Havas, B. S. Majewski, and
    K. R. Matthews, Experimental Mathematics 7, 125-136 (1998). Rows are kept in the reversed
    order of the Hermite normal form (zero rows come first), and are swapped by the Lovasz
    condition for the transformation matrix when both of them are zero.

    Parameters
    ----------
    A: array of Python integers, (m, n)

    Returns
    -------
    H: array of Python integers, (m, n)
    U: array of Python integers, (m, m)
        unimodular matrix s.t. H = np.dot(U, A)
    """
    m, n = A.shape
    state = _LLLHermiteNormalForm(A)

    for i in range(m):
        state.make_pivot_positive(i)

    k = 1
    while k < m:
        state.reduce(k, k - 1)
        state.make_pivot_positive(k)
        if state.should_swap(k):
            state.swap(k)
            k = max(k - 1, 1)
        else:
            for i in reversed(range(k - 1)):
                state.reduce(k, i)
            k += 1

    return (
        np.array(state.H[::-1], dtype=object).reshape(m, n),
        np.array(state.U[::-1], dtype=object).reshape(m, m),
    )


class _LLLHermiteNormalForm:
    """
    rows of H and U = transformation matrix, in Python integers, for _lll_hermite_normal_form

    Gram-Schmidt orthogonalization of U is kept in integers. Let u*_i be the i-th orthogonalized
    row of U:
        d[i + 1] = |u*_0|^2 ... |u*_i|^2
        lam[i][j] = d[j + 1] * <u_i, u*_j> / |u*_j|^2  (j < i)
    """

    def __init__(self, A):
        self.m, self.n = A.shape
        self.H = A.tolist()
        self.U = [[int(i == j) for j in range(self.m)] for i in range(self.m)]
        self.d = [1] * (self.m + 1)
        self.lam = [[0] * self.m for _ in range(self.m)]

    def pivot(self, i):
        return next((j for j, x in enumerate(self.H[i]) if x != 0), self.n)

    def make_pivot_positive(self, i):
        j = self.pivot(i)
        if j == self.n or self.H[i][j] > 0:
            return
        self.H[i] = [-x for x in self.H[i]]
        self.U[i] = [-x for x in self.U[i]]
        self.lam[i] = [-x for x in self.lam[i]]
        for r in range(i + 1, self.m):
            self.lam[r][i] *= -1

    def reduce(self, k, i):
        """subtract a multiple of the i-th row from the k-th row (i < k)"""
        H, U, d, lam = self.H, self.U, self.d, self.lam
        j = self.pivot(i)
        if j < self.n:
            q = H[k][j] // H[i][j]
        else:
            q = (2 * lam[k][i] + d[i + 1]) // (2 * d[i + 1])  # nearest integer
        if q == 0:
            return
        H[k] = [x - q * y for x, y in zip(H[k], H[i], strict=True)]
        U[k] = [x - q * y for x, y in zip(U[k], U[i], strict=True)]
        lam[k][i] -= q * d[i + 1]
        for r in range(i):
            lam[k][r] -= q * lam[i][r]

    def should_swap(self, k):
        d, lam = self.d, self.lam
        j1, j2 = self.pivot(k - 1), self.pivot(k)
        if j1 == self.n and j2 == self.n:
            # Lovasz condition with delta = 3/4
            return 4 * (d[k - 1] * d[k + 1] + lam[k][k - 1] ** 2) < 3 * d[k] ** 2
        return j1 <= j2

    def swap(self, k):
        """swap the (k-1)-th and k-th rows"""
        H, U, d, lam = self.H, self.U, self.d, self.lam
        H[k - 1], H[k] = H[k], H[k - 1]
        U[k - 1], U[k] = U[k], U[k - 1]
        lam[k - 1][: k - 1], lam[k][: k - 1] = lam[k][: k - 1], lam[k - 1][: k - 1]
        mu = lam[k][k - 1]
        for r in range(k + 1, self.m):
            x, y = lam[r][k - 1], lam[r][k]
            lam[r][k - 1] = (x * mu + y * d[k - 1]) // d[k]
            lam[r][k] = (x * d[k + 1] - y * mu) // d[k]
        d[k] = (d[k - 1] * d[k + 1] + mu**2) // d[k]


def _find_indivisible(diagonal):
    """
    return the smallest i s.t. diagonal[i] does not divide diagonal[i + 1]
    assume zeros come last.
    """
    for i in range(len(diagonal) - 1):
        if diagonal[i] != 0 and diagonal[i + 1] % diagonal[i] != 0:
            return i
    return None


def _to_fixed_width(A) -> NDArrayInt:
    """
    convert Python integers to the integer type of NumPy without wrapping around
    """
    try:
        return A.astype(int)
    except OverflowError:
        raise OverflowError(
            f"The normal form or its transformation matrix does not fit in {np.dtype(int)}."
        ) from None
