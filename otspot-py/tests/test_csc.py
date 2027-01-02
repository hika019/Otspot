"""Independent LP and QP oracles for Model.from_csc."""

import numpy as np
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]

import otspot


def test_lp_mixed_rows_and_variable_handles():
    # min -2x-y, x+y=4 and x<=3, hence (3,1). The extra row is free.
    a = sp.csc_matrix([[1, 1], [1, 0], [0, 1], [9, 2]])
    c = np.array([-2, 20, -1, 10], dtype=np.float32)[::2]
    model, (x, y) = otspot.Model.from_csc(
        c, a, np.array([4, -np.inf, 0, -np.inf]), np.array([4, 3, 2, np.inf]),
        lb=np.array([-np.inf, -1]), ub=np.array([5, np.inf]), name="mixed",
    )
    assert model.var_name(y) == "x1"
    c[:] = 0
    a.data[:] = 0
    result = model.solve()
    assert (result[x], result[y], result.objective()) == pytest.approx((3, 1, -7))
    model.add_constraint(x.leq(2))
    result = model.solve()
    assert (result[x], result[y], result.objective()) == pytest.approx((2, 2, -6))


def test_qp_full_hessian_and_empty_rows():
    # Q @ [1,2] == [6,5], so the unconstrained minimum is -8.
    q = sp.csc_array([[4, 1], [1, 2]], dtype=np.float32)
    model, (x, y) = otspot.Model.from_csc(
        np.array([-6, -5]), sp.csc_array((0, 2)), np.empty(0), np.empty(0), q=q,
    )
    result = model.solve()
    assert (result[x], result[y], result.objective()) == pytest.approx((1, 2, -8), abs=1e-5)


def test_unsorted_duplicates_and_empty_column():
    # x >= 1 and 2x <= 6, y has no matrix entries.
    a = sp.csc_array((np.array([3.0, 1.0, -1.0]), np.array([1, 0, 1], dtype=np.int64),
                      np.array([0, 3, 3], dtype=np.int64)), shape=(2, 2))
    model, (x, y) = otspot.Model.from_csc(
        np.array([-1, -2]), a, np.array([1, -np.inf]), np.array([np.inf, 6]),
        ub=np.array([5, 7]),
    )
    result = model.solve()
    assert (result[x], result[y], result.objective()) == pytest.approx((3, 7, -17))


@pytest.mark.parametrize(("lo", "hi", "cost", "optimum"), [
    (-np.inf, 4, 1, 0), (1, np.inf, 1, 1), (2, 5, -1, 5), (2, 5, 1, 2),
])
def test_row_bounds(lo, hi, cost, optimum):
    model, (x,) = otspot.Model.from_csc(
        np.array([cost]), sp.csc_matrix([[1]]), np.array([lo]), np.array([hi]),
    )
    assert model.solve()[x] == pytest.approx(optimum)


@pytest.mark.parametrize("bad", [
    {"a": sp.csr_matrix([[1]])}, {"q": sp.csr_matrix([[1]])},
    {"a": sp.csc_matrix([[np.nan]])}, {"q": sp.csc_matrix([[np.inf]])},
    {"a": sp.csc_matrix((2, 1))}, {"q": sp.csc_matrix((1, 2))},
    {"c": np.array([1, 2])}, {"c": np.array([np.inf])},
    {"c": np.array([1j])}, {"c": np.array([[1]])},
    {"row_lower": np.array([np.nan])}, {"row_upper": np.array([-1])},
    {"row_lower": np.empty(0)}, {"ub": np.array([-1])},
    {"lb": np.array([np.inf])}, {"ub": np.empty(0)},
])
def test_bad_input(bad):
    args = dict(c=np.array([1]), a=sp.csc_matrix([[1]]),
                row_lower=np.array([0]), row_upper=np.array([1]))
    with pytest.raises(otspot.InvalidInputError):
        otspot.Model.from_csc(**{**args, **bad})


@pytest.mark.parametrize(("field", "values"), [
    ("indices", [-1]), ("indices", [1]), ("indices", []), ("indices", [0.25]),
    ("indptr", [1, 1]), ("indptr", [0, 2]), ("indptr", [0]), ("indptr", [0, -1]),
    ("indptr", [0, 2, 1]),
])
def test_malformed_storage(field, values):
    n = 2 if len(values) == 3 else 1
    a = sp.csc_matrix((np.ones(1), ([0], [0])), shape=(1, n))
    setattr(a, field, np.array(values))
    with pytest.raises(otspot.InvalidInputError):
        otspot.Model.from_csc(np.ones(n), a, np.zeros(1), np.ones(1))


def test_unaligned_arrays():
    def unaligned(values):
        return np.frombuffer(b"x" + values.tobytes(), values.dtype, offset=1)

    a = sp.csc_matrix([[1.]])
    a.indices = unaligned(a.indices.astype(np.int64))
    model, (x,) = otspot.Model.from_csc(
        unaligned(np.array([-1.])), a, [0], [3],
    )
    assert model.solve()[x] == pytest.approx(3)


@pytest.mark.parametrize("field", ["a", "q"])
def test_dense_matrix_rejected(field):
    args = dict(c=[1], a=sp.csc_matrix([[1]]), row_lower=[0], row_upper=[1])
    args[field] = np.array([[1.]])
    with pytest.raises(otspot.InvalidInputError):
        otspot.Model.from_csc(**args)
