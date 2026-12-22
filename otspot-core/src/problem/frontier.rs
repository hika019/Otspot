//! Immutable branch history. Only a popped node owns a materialized copy.
use std::{
    collections::TryReserveError,
    ops::Deref,
    sync::{Arc, OnceLock},
};

#[cfg(test)]
thread_local! {
    pub(crate) static FAIL_RESTORE:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
}

pub(crate) type Interval = (f64, f64);
type Change = (usize, Interval);

/// Bound the recursive restore/drop path to one 512-byte array of frame
/// references on 64-bit machines. Dense edits checkpoint sooner.
const MAX_CHAIN: usize = 512 / size_of::<usize>();

#[derive(Debug)]
enum Layer {
    Full(Vec<Interval>),
    Cut(Arc<Layer>, Change),
    Patch(Arc<Layer>, Vec<Change>),
}

impl Layer {
    fn restore(&self, out: &mut Vec<Interval>) -> Result<(), TryReserveError> {
        match self {
            Self::Full(v) => {
                out.try_reserve_exact(v.len())?;
                out.extend_from_slice(v);
            }
            Self::Cut(base, (j, value)) => {
                base.restore(out)?;
                out[*j] = *value;
            }
            Self::Patch(base, edits) => {
                base.restore(out)?;
                for &(j, value) in edits {
                    out[j] = value;
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct NodeBounds {
    layer: Arc<Layer>,
    depth: usize,
    edits: usize,
    local: OnceLock<Vec<Interval>>,
}

impl From<Vec<Interval>> for NodeBounds {
    fn from(bounds: Vec<Interval>) -> Self {
        Self {
            layer: Arc::new(Layer::Full(bounds)),
            depth: 0,
            edits: 0,
            local: OnceLock::new(),
        }
    }
}

impl Clone for NodeBounds {
    fn clone(&self) -> Self {
        Self {
            layer: self.layer.clone(),
            depth: self.depth,
            edits: self.edits,
            local: OnceLock::new(),
        }
    }
}

impl NodeBounds {
    pub(crate) fn restore(&self) -> Result<&[Interval], TryReserveError> {
        if let Layer::Full(ref v) = *self.layer {
            return Ok(v);
        }
        if let Some(v) = self.local.get() {
            return Ok(v);
        }
        let mut out = Vec::new();
        #[cfg(test)]
        if FAIL_RESTORE.with(|flag| flag.replace(false)) {
            out.try_reserve_exact(usize::MAX)?;
        }
        self.layer.restore(&mut out)?;
        Ok(self.local.get_or_init(|| out))
    }

    #[cfg(test)]
    pub(crate) fn materialized(&self) -> bool {
        self.local.get().is_some()
    }

    fn checkpoint(&self, added: usize) -> bool {
        self.depth >= MAX_CHAIN
            || self
                .edits
                .saturating_add(added)
                .saturating_mul(size_of::<Change>())
                >= std::mem::size_of_val(&**self)
    }

    pub(crate) fn copy_values(&self) -> Result<Vec<Interval>, TryReserveError> {
        let mut out = Vec::new();
        let values = self.restore()?;
        out.try_reserve_exact(values.len())?;
        out.extend_from_slice(values);
        Ok(out)
    }

    /// Both children reference exactly the same version, including any
    /// propagation and reduced-cost changes made before the split.
    pub(crate) fn split(
        &self,
        j: usize,
        down: Interval,
        up: Interval,
    ) -> Result<(Self, Self), TryReserveError> {
        let checkpoint;
        let parent = if self.edits != 0 && self.checkpoint(1) {
            checkpoint = Self::from(self.copy_values()?);
            &checkpoint
        } else {
            self
        };
        let child = |interval| Self {
            layer: Arc::new(Layer::Cut(parent.layer.clone(), (j, interval))),
            depth: parent.depth + 1,
            edits: parent.edits + 1,
            local: OnceLock::new(),
        };
        Ok((child(down), child(up)))
    }

    fn attach(&mut self, values: Vec<Interval>, changes: Vec<Change>) {
        self.edits += changes.len();
        self.depth += 1;
        self.layer = Arc::new(Layer::Patch(self.layer.clone(), changes));
        self.local = OnceLock::from(values);
    }

    /// Apply a known sparse set of fixes to the popped node's private buffer.
    pub(crate) fn apply(&mut self, changes: Vec<Change>) -> Result<(), TryReserveError> {
        if changes.is_empty() {
            return Ok(());
        }
        let compact = self.checkpoint(changes.len());
        let mut values = match self.local.take() {
            Some(v) => v,
            None => self.copy_values()?,
        };
        for &(j, value) in &changes {
            values[j] = value;
        }
        if compact {
            *self = Self::from(values);
        } else {
            self.attach(values, changes);
        }
        Ok(())
    }

    /// A propagated vector is already private. Never make another full
    /// copy just to record it, even when the changes are dense.
    pub(crate) fn update(&mut self, values: Vec<Interval>) -> Result<(), TryReserveError> {
        assert_eq!(values.len(), self.len());
        let diff = || {
            self.iter()
                .zip(&values)
                .enumerate()
                .filter_map(|(j, (a, b))| {
                    (a.0.to_bits() != b.0.to_bits() || a.1.to_bits() != b.1.to_bits())
                        .then_some((j, *b))
                })
        };
        let count = diff().count();
        if count == 0 {
            return Ok(());
        }
        if self.checkpoint(count) {
            *self = Self::from(values);
        } else {
            let mut changes = Vec::new();
            changes.try_reserve_exact(count)?;
            changes.extend(diff());
            self.attach(values, changes);
        }
        Ok(())
    }
}

impl Deref for NodeBounds {
    type Target = [Interval];
    fn deref(&self) -> &Self::Target {
        match &*self.layer {
            Layer::Full(v) => v,
            _ => self
                .local
                .get()
                .expect("restore a popped node before using its bounds"),
        }
    }
}

#[cfg(test)]
impl PartialEq<Vec<Interval>> for NodeBounds {
    fn eq(&self, other: &Vec<Interval>) -> bool {
        &**self == other.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_history_matches_dense_after_repeated_splits_and_compaction() {
        let mut dense = vec![(0., 2_f64.powi(48)); 257];
        let mut node = NodeBounds::from(dense.clone());
        let mut seed = 0x7a53229a_u32;
        let mut saved = Vec::new();
        let mut checkpoints = 0;
        for step in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let j = seed as usize % dense.len();
            let (l, u) = dense[j];
            let m = l.midpoint(u);
            let (a, b) = node.split(j, (l, m), (m, u)).unwrap();
            assert!(!a.materialized() && !b.materialized());
            if a.depth <= node.depth {
                checkpoints += 1;
            }
            assert!(a.depth <= MAX_CHAIN);
            let (mut child, other) = if seed & 1 == 0 { (a, b) } else { (b, a) };
            if step % 43 == 0 {
                let mut sibling = dense.clone();
                if seed & 1 == 0 {
                    sibling[j].0 = m;
                } else {
                    sibling[j].1 = m;
                }
                saved.push((other, sibling));
            }
            if seed & 1 == 0 {
                dense[j].1 = m;
            } else {
                dense[j].0 = m;
            }
            assert_eq!(child.restore().unwrap(), dense);
            if step % 9 == 0 {
                let k = (j + 1) % dense.len();
                dense[k].0 = dense[k].0.midpoint(dense[k].1);
                child.update(dense.clone()).unwrap();
            }
            node = child;
        }
        assert!(checkpoints > 0);
        for (sibling, expected) in saved.into_iter().rev() {
            assert_eq!(sibling.restore().unwrap(), expected);
        }
        let mut fixed = node.copy_values().unwrap();
        for pair in &mut fixed {
            pair.1 = pair.0;
        }
        node.update(fixed.clone()).unwrap();
        assert_eq!(node.depth, 0);
        assert_eq!(&*node, fixed);
    }

    #[test]
    fn frontier_sparse_children_share_only_immutable_history() {
        let n = 10_000;
        let root = NodeBounds::from(vec![(0., 4.); n]);
        let (mut left, right) = root.split(0, (0., 1.), (2., 4.)).unwrap();
        let (Layer::Cut(a, _), Layer::Cut(b, _)) = (&*left.layer, &*right.layer) else {
            panic!("dense children");
        };
        assert!(Arc::ptr_eq(a, b) && Arc::ptr_eq(a, &root.layer));
        drop(root);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut propagated = left.copy_values().unwrap();
                propagated[1].1 = 1.;
                left.update(propagated).unwrap();
                let (_, descendant) = left.split(2, (0., 2.), (3., 4.)).unwrap();
                assert_eq!(
                    descendant.restore().unwrap()[..3],
                    [(0., 1.), (0., 1.), (3., 4.)]
                );
            });
            scope.spawn(|| {
                assert_eq!(
                    right.restore().unwrap()[..3],
                    [(2., 4.), (0., 4.), (0., 4.)]
                )
            });
        });
    }
}
