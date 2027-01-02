//! Interruptible right-looking LDLᵀ in faer's identity-ordered supernode layout.
use super::*;
use faer::linalg::cholesky::ldlt::factor;
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::solve_unit_lower_triangular_in_place;
use faer::{Accum, MatMut};
use supernodal::SymbolicSupernodalCholesky as Plan;

/// Match faer's dense LDL panel size. A single update costs at most 2·128³ flops.
const BLOCK: usize = 128;

/// A symmetric permutation preserves inertia. Try AMD only when supernodal
/// storage exceeds even the two triangles of Q, and keep the smaller plan.
pub(super) fn psd_plan(
    q: CscMatrix,
    stop: &impl Fn() -> bool,
) -> Result<(CscMatrix, SymbolicCholesky<usize>), LdlError> {
    if stop() {
        return Err(LdlError::DeadlineExceeded);
    }
    let natural = build_symbolic_hl(csc_upper_to_faer_upper(&q))?;
    if matches!(natural.raw(), SymbolicCholeskyRaw::Supernodal(_))
        && natural.len_val() > q.values.len().saturating_mul(2)
    {
        if stop() {
            return Err(LdlError::DeadlineExceeded);
        }
        let n = q.ncols;
        let perm = amd_with_deadline(n, &q.col_ptr, &q.row_ind, None);
        if stop() {
            return Err(LdlError::DeadlineExceeded);
        }
        let (cols, rows, values) = permute_sym_upper(n, &q.col_ptr, &q.row_ind, &q.values, &perm);
        let ordered = CscMatrix::from_raw_parts(n, n, cols, rows, values);
        if stop() {
            return Err(LdlError::DeadlineExceeded);
        }
        if let Ok(trial) = build_symbolic_hl(csc_upper_to_faer_upper(&ordered)) {
            if trial.len_val() < natural.len_val() {
                return Ok((ordered, trial));
            }
        }
    }
    Ok((q, natural))
}

pub(super) fn scratch(n: usize) -> StackReq {
    let size = n.min(BLOCK);
    StackReq::any_of(&[
        factor::cholesky_in_place_scratch::<f64>(size, DEFAULT_PAR, Default::default()),
        StackReq::new::<f64>(2 * size * size),
    ])
}

#[derive(Clone, Copy)]
struct Node<'a> {
    start: usize,
    end: usize,
    pattern: &'a [usize],
    base: usize,
}

impl<'a> Node<'a> {
    fn at(plan: &'a Plan<usize>, col: usize) -> Self {
        let s = plan.supernode_end().partition_point(|&end| end <= col);
        let node = plan.supernode(s);
        Self {
            start: node.start(),
            end: plan.supernode_end()[s],
            pattern: node.pattern(),
            base: plan.col_ptr_for_val()[s],
        }
    }

    fn height(self) -> usize {
        self.end - self.start + self.pattern.len()
    }

    fn offset(self, col: usize) -> usize {
        self.base + (col - self.start) * self.height()
    }

    fn local(self, row: usize) -> usize {
        if row < self.end {
            row - self.start
        } else {
            self.end - self.start
                + self
                    .pattern
                    .binary_search(&row)
                    .expect("symbolic fill includes the update")
        }
    }

    fn global(self, row: usize) -> usize {
        let j = row + self.start;
        if j < self.end {
            j
        } else {
            self.pattern[j - self.end]
        }
    }
}

pub(super) fn factorize(
    plan: &Plan<usize>,
    upper: SparseColMatRef<'_, usize, f64>,
    reg: LdltRegularization<'_, f64>,
    stop: &impl Fn() -> bool,
) -> Result<Vec<f64>, LdlError> {
    let mut values = vec![0.; plan.len_val()];
    let mut mem = MemBuffer::new(scratch(plan.ncols()));
    let stack = MemStack::new(&mut mem);
    for j in 0..plan.ncols() {
        if stop() {
            return Err(LdlError::DeadlineExceeded);
        }
        for (k, (i, v)) in upper.row_idx_of_col(j).zip(upper.val_of_col(j)).enumerate() {
            if k != 0 && k.is_multiple_of(BLOCK * BLOCK) && stop() {
                return Err(LdlError::DeadlineExceeded);
            }
            if i <= j {
                let node = Node::at(plan, i);
                values[node.offset(i) + node.local(j)] += v;
            }
        }
    }
    for &start in plan.supernode_begin() {
        let node = Node::at(plan, start);
        for j in (start..node.end).step_by(BLOCK) {
            if stop() {
                return Err(LdlError::DeadlineExceeded);
            }
            let width = BLOCK.min(node.end - j);
            let next = node.offset(j + width);
            let (done, remaining) = values.split_at_mut(next);
            let panel = MatMut::from_column_major_slice_mut(
                &mut done[node.offset(j)..],
                node.height(),
                width,
            )
            .subrows_mut(j - start, node.height() - (j - start));
            let (mut diag, mut lower) = panel.split_at_row_mut(width);
            let result = factor::cholesky_in_place(
                diag.rb_mut(),
                reg,
                DEFAULT_PAR,
                stack,
                Default::default(),
            );
            if stop() {
                return Err(LdlError::DeadlineExceeded);
            }
            result.map_err(|_| LdlError::SingularOrIndefinite)?;
            for r in (0..lower.nrows()).step_by(BLOCK) {
                if stop() {
                    return Err(LdlError::DeadlineExceeded);
                }
                let count = BLOCK.min(lower.nrows() - r);
                let mut part = lower.rb_mut().subrows_mut(r, count);
                solve_unit_lower_triangular_in_place(
                    diag.rb(),
                    part.rb_mut().transpose_mut(),
                    DEFAULT_PAR,
                );
                for k in 0..width {
                    let scale = diag[(k, k)].recip();
                    for i in 0..count {
                        part[(i, k)] *= scale;
                    }
                }
            }
            // Each trailing column belongs to one future panel or sparse supernode.
            let global = |i| node.global(j - start + width + i);
            let tile = lower.nrows().min(BLOCK);
            let (mut weighted, rest) = stack.make_with(tile * width, |_| 0.0f64);
            let (mut product, _) = rest.make_with(tile * tile, |_| 0.0f64);
            let mut col = 0;
            while col < lower.nrows() {
                let target = Node::at(plan, global(col));
                let mut count = 1;
                while count < BLOCK
                    && col + count < lower.nrows()
                    && global(col + count) < target.end
                {
                    count += 1;
                }
                let mut weighted = MatMut::from_column_major_slice_mut(
                    &mut weighted[..count * width],
                    count,
                    width,
                );
                for k in 0..width {
                    for i in 0..count {
                        weighted[(i, k)] = lower[(col + i, k)] * diag[(k, k)];
                    }
                }
                // Source rows form a sorted subset of the target. Continue the
                // merge across tiles instead of searching per nonzero.
                let mut local = global(col) - target.start;
                for r in (col..lower.nrows()).step_by(BLOCK) {
                    if stop() {
                        return Err(LdlError::DeadlineExceeded);
                    }
                    let height = BLOCK.min(lower.nrows() - r);
                    let mut delta = MatMut::from_column_major_slice_mut(
                        &mut product[..height * count],
                        height,
                        count,
                    );
                    matmul(
                        delta.rb_mut(),
                        Accum::Replace,
                        lower.rb().subrows(r, height),
                        weighted.rb().transpose(),
                        -1.,
                        DEFAULT_PAR,
                    );
                    let mut offsets = [0; BLOCK];
                    for (i, idx) in offsets[..height].iter_mut().enumerate() {
                        let row = global(r + i);
                        if target.global(local) < row {
                            // Bound the scan even if the source skips a long run.
                            if local + BLOCK < target.height() && target.global(local + BLOCK) < row
                            {
                                local = target.local(row);
                            } else {
                                while target.global(local) < row {
                                    local += 1;
                                }
                            }
                        }
                        debug_assert_eq!(target.global(local), row);
                        *idx = local;
                        local += 1;
                    }
                    for k in 0..count {
                        let base = target.offset(global(col + k)) - next;
                        for i in (col + k).saturating_sub(r)..height {
                            remaining[base + offsets[i]] += delta[(i, k)];
                        }
                    }
                }
                col += count;
            }
        }
    }
    if stop() {
        return Err(LdlError::DeadlineExceeded);
    }
    Ok(values)
}
