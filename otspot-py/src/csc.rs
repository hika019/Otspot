//! Bulk import for Python CSC models. Copy inputs before constructing expressions.

use crate::errors::InvalidInputError;
use crate::model::PyModel;
use crate::variable::PyVariable;
use otspot_model::{Expression, Model, QuadExpr};
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

fn invalid(message: impl Into<String>) -> PyErr {
    InvalidInputError::new_err(message.into())
}

fn vector<'py>(
    array: &Bound<'py, PyAny>,
    field: &str,
    indices: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = array.py().import("numpy")?;
    let values = numpy.call_method1("asarray", (array,))?;
    let kind = values
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<char>()?;
    let (kinds, dtype) = if indices {
        ("iu", "int64")
    } else {
        ("biuf", "float64")
    };
    if values.getattr("ndim")?.extract::<usize>()? != 1 || !kinds.contains(kind) {
        return Err(invalid(format!(
            "{field} must be a one-dimensional {dtype}-compatible array"
        )));
    }
    numpy.call_method1("require", (values, dtype, "A"))
}

fn values(array: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<f64>> {
    PyBuffer::<f64>::get(&vector(array, field, false)?)?.to_vec(array.py())
}

fn indices(array: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<usize>> {
    PyBuffer::<i64>::get(&vector(array, field, true)?)?
        .to_vec(array.py())?
        .into_iter()
        .map(|i| usize::try_from(i).map_err(|_| invalid(format!("invalid {field}"))))
        .collect()
}

struct Csc {
    data: Vec<f64>,
    rows: Vec<usize>,
    ptr: Vec<usize>,
}

impl Csc {
    fn read(matrix: &Bound<'_, PyAny>, field: &str, m: usize, n: usize) -> PyResult<Self> {
        if !matrix.hasattr("format")?
            || !matrix.getattr("format")?.eq("csc")?
            || matrix.getattr("shape")?.extract::<(usize, usize)>()? != (m, n)
        {
            return Err(invalid(format!(
                "{field} must be CSC with shape ({m}, {n})"
            )));
        }
        let data = values(&matrix.getattr("data")?, "data")?;
        let rows = indices(&matrix.getattr("indices")?, "indices")?;
        let ptr = indices(&matrix.getattr("indptr")?, "indptr")?;
        if ptr.len() != n + 1
            || ptr[0] != 0
            || ptr[n] != data.len()
            || !ptr.is_sorted()
            || rows.len() != data.len()
            || rows.iter().any(|&i| i >= m)
            || !data.iter().all(|v| v.is_finite())
        {
            return Err(invalid(format!(
                "invalid {field} CSC storage or non-finite coefficient"
            )));
        }
        Ok(Self { data, rows, ptr })
    }

    fn entries(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.ptr
            .windows(2)
            .enumerate()
            .flat_map(move |(j, p)| (p[0]..p[1]).map(move |k| (self.rows[k], j, self.data[k])))
    }
}

fn bounds(lower: Vec<f64>, upper: Vec<f64>, size: usize, field: &str) -> PyResult<Vec<(f64, f64)>> {
    if lower.len() != size || upper.len() != size {
        return Err(invalid(format!("{field} bounds must have length {size}")));
    }
    lower
        .into_iter()
        .zip(upper)
        .enumerate()
        .map(|(i, (lo, hi))| {
            if lo <= hi && lo != f64::INFINITY && hi != f64::NEG_INFINITY {
                Ok((lo, hi))
            } else {
                Err(invalid(format!("invalid {field} bounds at index {i}")))
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build(
    c: &Bound<'_, PyAny>,
    a: &Bound<'_, PyAny>,
    row_lower: &Bound<'_, PyAny>,
    row_upper: &Bound<'_, PyAny>,
    lb: Option<&Bound<'_, PyAny>>,
    ub: Option<&Bound<'_, PyAny>>,
    q: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<(PyModel, Vec<PyVariable>)> {
    let c = values(c, "c")?;
    if !c.iter().all(|v| v.is_finite()) {
        return Err(invalid("c must be finite"));
    }
    let n = c.len();
    let lower = values(row_lower, "row_lower")?;
    let m = lower.len();
    let row_bounds = bounds(lower, values(row_upper, "row_upper")?, m, "row")?;
    let var_bounds = bounds(
        lb.map(|v| values(v, "lb"))
            .transpose()?
            .unwrap_or_else(|| vec![0.; n]),
        ub.map(|v| values(v, "ub"))
            .transpose()?
            .unwrap_or_else(|| vec![f64::INFINITY; n]),
        n,
        "variable",
    )?;
    let a = Csc::read(a, "a", m, n)?;
    let q = q.map(|q| Csc::read(q, "q", n, n)).transpose()?;
    let mut model = Model::new(name);
    let vars: Vec<_> = var_bounds
        .into_iter()
        .enumerate()
        .map(|(j, (lo, hi))| model.add_var(&format!("x{j}"), lo, hi))
        .collect();
    let mut rows = vec![Expression::default(); m];
    for (i, j, v) in a.entries() {
        rows[i] = std::mem::take(&mut rows[i]) + v * vars[j];
    }
    for (row, (lo, hi)) in rows.into_iter().zip(row_bounds) {
        match (lo.is_finite(), hi.is_finite()) {
            (true, true) if lo == hi => model.add_constraint(row.eq_constraint(lo)),
            (true, true) => model
                .add_constraint(row.clone().geq(lo))
                .add_constraint(row.leq(hi)),
            (true, false) => model.add_constraint(row.geq(lo)),
            (false, true) => model.add_constraint(row.leq(hi)),
            (false, false) => continue,
        };
    }
    let linear = c
        .into_iter()
        .zip(&vars)
        .fold(Expression::default(), |sum, (v, &x)| sum + v * x);
    let mut objective = QuadExpr::from(linear);
    if let Some(q) = q {
        for (i, j, v) in q.entries() {
            objective = objective + (0.5 * v) * (vars[i] * vars[j]);
        }
    }
    model.minimize(objective);
    Ok((PyModel(model), vars.into_iter().map(PyVariable).collect()))
}
