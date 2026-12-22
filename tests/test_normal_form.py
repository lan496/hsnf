# Copyright (c) 2019 Kohei Shinohara
# Distributed under the terms of the MIT License.
import numpy as np
import pytest

from hsnf import (
    column_style_hermite_normal_form,
    row_style_hermite_normal_form,
    smith_normal_form,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def exact(A):
    """
    Return A as an array of Python integers, which never overflow
    """
    return np.array(A, dtype=object)


def determinant(A) -> int:
    """
    Return the determinant of integer matrix A by Bareiss algorithm without rounding
    """
    A = [[int(x) for x in row] for row in A]
    n = len(A)
    if n == 0:
        return 1

    sign, prev = 1, 1
    for k in range(n - 1):
        p = next((i for i in range(k, n) if A[i][k] != 0), None)
        if p is None:
            return 0
        if p != k:
            A[k], A[p] = A[p], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
        prev = A[k][k]
    return sign * A[-1][-1]


def is_unimodular(A) -> bool:
    """
    Return True if A is unimodular matrix
    """
    return abs(determinant(A)) == 1


def verify_snf(M, D, L, R):
    """
    Assert (D, L, R) is SNF decomposition of M
    """
    assert np.array_equal(exact(L) @ exact(M) @ exact(R), D)

    D_diag = np.diagonal(D)
    rank = np.count_nonzero(D_diag)
    assert rank == np.count_nonzero(D)
    assert np.all(D_diag[:rank] > 0)

    for i in range(rank - 1):
        assert D_diag[i + 1] % D_diag[i] == 0

    assert is_unimodular(L)
    assert is_unimodular(R)


def test_snf_small():
    M = np.array([[2, 4, 4], [-6, 6, 12], [10, 4, 16]])
    D, L, R = smith_normal_form(M)
    assert np.allclose(D, np.diag([2, 2, 156]))
    verify_snf(M, D, L, R)


def test_snf_random(rng):
    # test for square and non-square matrices
    list_size = [(100, 3, 7), (100, 11, 5), (100, 13, 13)]

    for size in list_size:
        X = rng.integers(-1, 1, size=size)
        for i in range(size[0]):
            D, L, R = smith_normal_form(X[i])
            verify_snf(X[i], D, L, R)


@pytest.mark.parametrize("shape", [(8, 8), (7, 11), (11, 7)])
def test_snf_random_large_entries(rng, shape):
    # Elementary operations made the transformation matrices of 8x8 matrices overflow int64
    # without any error
    for _ in range(100):
        M = rng.integers(-9, 9, size=shape, endpoint=True)
        D, L, R = smith_normal_form(M)
        verify_snf(M, D, L, R)


def test_snf_overflow():
    # D = diag(1, 3^20 * 2^40) does not fit in int64
    M = np.array([[3**20, 0], [0, 2**40]])
    with pytest.raises(OverflowError):
        smith_normal_form(M)


def verify_row_style_hnf(M, H, L):
    assert np.array_equal(exact(L) @ exact(M), H)
    assert is_unimodular(L)

    # Pivots are positive and move to the right, zero rows come last, and the entries above
    # each pivot are in [0, pivot)
    prev = -1
    for i, row in enumerate(H):
        nonzero = np.flatnonzero(row)
        if nonzero.size == 0:
            assert np.count_nonzero(H[i:]) == 0
            break
        j = nonzero[0]
        assert j > prev
        assert H[i, j] > 0
        assert np.all((0 <= H[:i, j]) & (H[:i, j] < H[i, j]))
        prev = j


def verify_column_style_hnf(M, H, R):
    verify_row_style_hnf(M.T, H.T, R.T)


def test_hnf_small():
    A = np.array(
        [
            [2, 3, 6, 2],
            [5, 6, 1, 6],
            [8, 3, 1, 1],
        ]
    )
    H, L = row_style_hermite_normal_form(A)
    H_expect = np.array(
        [
            [1, 0, 50, -11],
            [0, 3, 28, -2],
            [0, 0, 61, -13],
        ]
    )
    assert np.allclose(H, H_expect)
    verify_row_style_hnf(A, H, L)


def test_hnf_random(rng):
    # test for square and non-square matrices
    list_size = [(100, 3, 7), (100, 11, 5), (100, 13, 13)]

    for size in list_size:
        X = rng.integers(-1, 1, size=size)
        for i in range(size[0]):
            H, L = row_style_hermite_normal_form(X[i])
            verify_row_style_hnf(X[i], H, L)

            H, R = column_style_hermite_normal_form(X[i])
            verify_column_style_hnf(X[i], H, R)


@pytest.mark.parametrize("shape", [(10, 10), (12, 12), (7, 11), (11, 7)])
def test_hnf_random_large_entries(rng, shape):
    for _ in range(100):
        M = rng.integers(-9, 9, size=shape, endpoint=True)
        H, L = row_style_hermite_normal_form(M)
        verify_row_style_hnf(M, H, L)

        H, R = column_style_hermite_normal_form(M)
        verify_column_style_hnf(M, H, R)


def test_hnf_uniqueness():
    A1 = np.array([[3, 3, 1, 4], [0, 1, 0, 0], [0, 0, 19, 16], [0, 0, 0, 3]])
    H1_row_exp = np.array([[3, 0, 1, 1], [0, 1, 0, 0], [0, 0, 19, 1], [0, 0, 0, 3]])
    H1_row_act, _ = row_style_hermite_normal_form(A1)
    assert np.allclose(H1_row_act, H1_row_exp)

    A2 = np.array(
        [
            [0, 0, 5, 0, 1, 4],
            [0, 0, 0, -1, -4, 99],
            [0, 0, 0, 20, 19, 16],
            [0, 0, 0, 0, 2, 1],
            [0, 0, 0, 0, 0, 3],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    # The 4x4 minors of A2[:, 2:] have gcd 15, so the pivots multiply to 15
    H2_row_exp = np.array(
        [
            [0, 0, 5, 0, 0, 2],
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0, 0, 1, 2],
            [0, 0, 0, 0, 0, 3],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    H2_row_act, _ = row_style_hermite_normal_form(A2)
    assert np.allclose(H2_row_act, H2_row_exp)

    A3 = np.array([[2, 3, 6, 2], [5, 6, 1, 6], [8, 3, 1, 1]])
    H3_row_exp = np.array([[1, 0, 50, -11], [0, 3, 28, -2], [0, 0, 61, -13]])
    H3_row_act, _ = row_style_hermite_normal_form(A3)
    assert np.allclose(H3_row_act, H3_row_exp)
