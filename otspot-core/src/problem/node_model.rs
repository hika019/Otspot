//! Worker-private storage for bound changes against one immutable model.
//! A coefficient or row change requires a new borrow and a new workspace.

use super::LpProblem;
use crate::qp::QpProblem;
use std::cell::Cell;

type Bounds = [(f64, f64)];

pub(crate) trait Bounded: Clone {
    fn bounds(&self) -> &Bounds;
    fn bounds_mut(&mut self) -> &mut Vec<(f64, f64)>;
}

impl Bounded for LpProblem {
    fn bounds(&self) -> &Bounds {
        &self.bounds
    }
    fn bounds_mut(&mut self) -> &mut Vec<(f64, f64)> {
        &mut self.bounds
    }
}

impl Bounded for QpProblem {
    fn bounds(&self) -> &Bounds {
        &self.bounds
    }
    fn bounds_mut(&mut self) -> &mut Vec<(f64, f64)> {
        &mut self.bounds
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static NODE_COPIES: Cell<usize> = const { Cell::new(0) };
}

pub(crate) struct NodeModel<'a, T> {
    root: &'a T,
    scratch: Cell<Option<Box<T>>>,
}

impl<'a, T> From<&'a T> for NodeModel<'a, T> {
    fn from(root: &'a T) -> Self {
        Self {
            root,
            scratch: Cell::new(None),
        }
    }
}

impl<T: Bounded> NodeModel<'_, T> {
    pub(crate) fn root(&self) -> &T {
        self.root
    }

    pub(crate) fn with_bounds<V>(&self, bounds: &Bounds, solve: impl FnOnce(&T) -> V) -> V {
        let original = self.root.bounds();
        if original.len() == bounds.len()
            && original
                .iter()
                .zip(bounds)
                .all(|(&(l, u), &(a, b))| l.to_bits() == a.to_bits() && u.to_bits() == b.to_bits())
        {
            return solve(self.root);
        }
        // Take the slot so nested calls cannot see this attempt and unwind
        // discards it. Before exposing any scratch, replace the entire box.
        let mut model = self.scratch.take().unwrap_or_else(|| {
            #[cfg(test)]
            NODE_COPIES.set(NODE_COPIES.get() + 1);
            Box::new(self.root.clone())
        });
        bounds.clone_into(model.bounds_mut());
        let result = solve(&model);
        self.scratch.set(Some(model));
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use otspot_num::sparse::CscMatrix;
    use std::{panic::AssertUnwindSafe, sync::Arc};

    #[test]
    fn bound_workspace_overwrites_poison_and_discards_unwound_attempts() {
        let root = LpProblem::new(vec![1., 2.], CscMatrix::new(0, 2), vec![]).unwrap();
        let mut model = NodeModel::from(&root);
        model.with_bounds(&root.bounds, |m| assert!(std::ptr::eq(m, &root)));
        assert!(model.scratch.get_mut().is_none());
        let parent = [(0., 4.), (2., 2.)];
        let child = [(1., 1.), (3., 5.)];
        model.with_bounds(&parent, |outer| {
            assert!(Arc::ptr_eq(&outer.a, &root.a));
            model.with_bounds(&child, |inner| assert_eq!(inner.bounds, child));
            assert_eq!(outer.bounds, parent);
        });
        let slot = model.scratch.get_mut().as_mut().unwrap();
        let storage = (slot.c.as_ptr(), slot.bounds.as_ptr());
        slot.bounds.fill((f64::NAN, f64::NAN));
        model.with_bounds(&child, |m| {
            assert_eq!(m.bounds, child);
            assert_eq!((m.c.as_ptr(), m.bounds.as_ptr()), storage);
        });
        let failed = std::panic::catch_unwind(AssertUnwindSafe(|| {
            model.with_bounds(&parent, |_| panic!("abort trial"))
        }));
        assert!(failed.is_err());
        assert!(model.scratch.get_mut().is_none());
        model.with_bounds(&child, |m| assert_eq!(m.bounds, child));
        assert_eq!(root.bounds, [(0., f64::INFINITY); 2]);
    }
}
