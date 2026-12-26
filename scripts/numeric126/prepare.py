"""Instrument only an isolated workspace copy for the #126 nextest probe."""
from pathlib import Path
import shutil
import sys

here = Path(__file__).resolve().parent
public = len(sys.argv) > 2
root = Path(sys.argv[2]).resolve() if public else here.parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir()
for f in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
    shutil.copy(root / f, out)
for d in [root / "src", *root.glob("otspot-*")]:
    if d.is_dir():
        shutil.copytree(d, out / d.name, ignore=shutil.ignore_patterns("target", ".venv"))
(out / "data").symlink_to(here.parents[1] / "data", target_is_directory=True)
(out / "tests").mkdir()
probe = (here / "probe.rs").read_text()
guard = "#[cfg(any())]" if public else ""
(out / "tests/numeric126.rs").write_text(probe.replace("#[cfg(instrument)]", guard))
if public:
    sys.exit()
core = out / "otspot-core/src"


def insert(file, token, body):
    src = file.read_text()
    assert token in src
    file.write_text(src.replace(token, body, 1))


def append(file, body):
    with file.open("a") as f:
        f.write("\n" + body + "\n")


lu = core / "basis/lu.rs"
# Include only the diagnostic LU entry points in this instrumented copy.
for item in [
    "use otspot_num::{ScopeBudget, StopReason};",
    "use std::time::Instant;",
    "    pub(crate) fn factorize_timed(",
    "    fn factorize_inner(",
    "    pub(crate) fn factorize_with_context(",
    "pub(crate) fn solve_ftran(",
]:
    insert(lu, "#[cfg(test)]\n" + item, item.lstrip())
key = "let symbolic = factorize_symbolic_lu(a_sym, symbolic_params);"
insert(lu, key, "fire(ctx, 0); " + key)
insert(lu, "&|| ctx.charge_work(1).is_err()", """&|| match ctx.charge_work(1) {
    Err(_) => true, Ok(col) => { fire(ctx, col as usize); false }
}""")
key = "let factor = LuFactorization {"
insert(lu, key, """if let Ok(mut b) = BASIS.lock() {
    if b.as_ref().is_none_or(|p| p.nnz() < values.len()) {
        *b = Some(CscMatrix::from_raw_parts(m, m, col_ptr, row_ind, values));
    }
}
""" + key)
append(lu, (here / "latency.rs").read_text())
append(core / "lib.rs", "pub use basis::lu::latency;")
fac = core / "qp/ipm_core/ippmm/factorize.rs"
key = "fac_opt = Some(f);"
insert(fac, key, """if use_pre_permuted {
    snapshot(ctx, mat_for_factor, caches.aug_permuted.as_ref().unwrap().matrix(),
             perm, &f, rho_retry, delta_retry);
}
""" + key)
append(fac, (here / "snapshot.rs").read_text())
insert(core / "options.rs", "pub(crate) schur_hint:", "pub schur_hint:")

linalg = out / "otspot-num/src/linalg"
append(linalg / "ldl.rs", """
impl LdlFactorizationAmd {
    pub fn record_factor(&self, name: &str) {
        let SymbolicCholeskyRaw::Simplicial(s) = self.symbolic.raw() else {
            panic!("HS76 probe requires simplicial LDL");
        };
        let parts: Vec<_> = self.l_values.iter().map(|&v| [v, 0.]).collect();
        println!("LDL {name} {:?} {:?} {:?} {:?}", self.perm, s.col_ptr(), s.row_idx(), parts);
    }
}
""")
append(linalg / "ldl_dd.rs", """
impl LdlFactorizationDdAmd {
    pub fn record_factor(&self, name: &str) {
        let mut ptr = vec![0];
        let mut idx = Vec::new();
        let mut parts = Vec::new();
        for j in 0..self.n {
            idx.push(j);
            parts.push([self.d[j].hi(), self.d[j].lo()]);
            for k in self.l_col_ptr[j]..self.l_col_ptr[j + 1] {
                idx.push(self.l_row_ind[k]);
                parts.push([self.l_values[k].hi(), self.l_values[k].lo()]);
            }
            ptr.push(idx.len());
        }
        println!("LDL {name} {:?} {ptr:?} {idx:?} {parts:?}", self.perm);
    }
}
""")
