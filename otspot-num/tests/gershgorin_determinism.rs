//! Sentinel for the gershgorin psd-shift accumulation-order determinism fix.
//!
//! このファイルを `otspot-num/tests/` (integration test crate) に置いている理由:
//! CI の sentinel red ベースラインは「テスト定義ファイルだけ」を base ツリーへ
//! overlay する。unit test を `gershgorin/tests.rs` に置くと、base 側の
//! `gershgorin.rs` は inline `mod tests` を宣言しているため overlay された新
//! ファイルがモジュールツリーに取り込まれず、ベースライン実行でテスト自体が
//! 存在しない (非到達 = red 証明が空振りになる)。integration test は base の
//! production code だけでコンパイル・実行され、非決定な加算順そのものを
//! 検出して fail するため、fail-on-base 証明が実挙動で成立する。

use otspot_num::linalg::gershgorin::psd_shift_from_gershgorin;
use otspot_num::sparse::CscMatrix;

fn upper_tri(n: usize, entries: &[(usize, usize, f64)]) -> CscMatrix {
    let rows: Vec<usize> = entries.iter().map(|&(r, _, _)| r).collect();
    let cols: Vec<usize> = entries.iter().map(|&(_, c, _)| c).collect();
    let vals: Vec<f64> = entries.iter().map(|&(_, _, v)| v).collect();
    CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap()
}

/// sentinel: psd shift の加算順序決定論化 (issue 70) — canonical 集約の走査を
/// (i,j) 昇順に固定しない (HashMap iter に戻す) と、seed 依存の結合順で
/// knife-edge 入力の shift が ulp 単位で揺れ、複数呼び出しのビット一致が崩れて fail。
///
/// 設計: row 0 に寄与する off-diag を {1.0, 1.0, 2^53} に構成する。昇順固定では
/// (1+1) が先に加算され shift = 2^53 + 2 (厳密値)。HashMap 走査順が
/// (1, H, 1) 等の順序になると 1 が ulp(2^53)=2 未満で丸め落ちし shift = 2^53
/// に退化するため、順序の揺れがそのままビット差になる。std HashMap は
/// インスタンス毎に seed が変わるため、同一入力の再呼び出し 64 回すべてで
/// 旧実装は概確に分歧する (誤 PASS 確率 ~2^-166)。
#[test]
fn psd_shift_accumulation_order_is_deterministic() {
    const H: f64 = 9007199254740992.0; // 2^53, ulp = 2
    let q = upper_tri(4, &[(0, 1, 1.0), (0, 2, 1.0), (0, 3, H)]);
    let expected = (H + 2.0).to_bits();
    for _ in 0..64 {
        assert_eq!(
            psd_shift_from_gershgorin(&q).to_bits(),
            expected,
            "加算順非決定により shift が (1+1)+2^53 = 2^53+2 の昇順基準値と一致しない"
        );
    }
    // full-symmetric 表記 (全 edge を両方向) でも同一ビットであること。
    let full = CscMatrix::from_triplets(
        &[0, 0, 0, 1, 2, 3],
        &[1, 2, 3, 0, 0, 0],
        &[1.0, 1.0, H, 1.0, 1.0, H],
        4,
        4,
    )
    .unwrap();
    assert_eq!(psd_shift_from_gershgorin(&full).to_bits(), expected);
}
