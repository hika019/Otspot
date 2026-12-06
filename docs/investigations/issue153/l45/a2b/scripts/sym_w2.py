#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A-2(1)(2): SOC(d) の密 W^2 = P(w) = 2 w w^T - jdet(w) J の固有系を sympy で記号導出.

命題 (実数上. 浮動小数挙動は f1_*.py に分離):
 S1 2x2 帰着: P(w) は span{e0, w1/|w1|} 上で不変 (2x2 块
    [[w0^2+tau^2, 2 w0 tau],[2 w0 tau, w0^2+tau^2]], tau=|w1|)、
    補空間 {x0=0, x1 perp w1} (dim d-2) 上は jdet(w)·I。
    固有多項式 = ((L-(w0^2+tau^2))^2 - 4 w0^2 tau^2)(L-(w0^2-tau^2))^{d-2}.
 S2 SPD 条件: P(w) SPD ⇔ jdet(w) > 0 (d>=3); d=2 は jdet!=0 でも SPD。
    P(-w)=P-w なので int(-Q) でも SPD — 「w in int Q」は必要十分ではない。
 S3 NT 正規化 (jdet(wbar)=1): spec W^2 = eta^2{(w0+t)^2, (w0+t)^-2, 1^{d-2}},
    lambda_min = eta^2 (w0-t)^2, kappa = (w0+t)^4。境界距離 d(w,dQ)=(w0-t)/sqrt2。
 S4 apply_soc 閉形式 A=[w0,w1^T; w1, I+w1w1^T/(1+w0)]: A=A^T, A^2=P(w),
    JAJ = A^{-1} を d=3 で記号検証。
 S5 NT identity: dot を「素のユークリッド内積」sbar.zbar (コードの dot と同じ) とし
    gamma=sqrt((1+dot)/2), wbar=(sbar+J zbar)/(2 gamma) → jdet(wbar)=1。
    num 分解: jdet(sbar+J zbar) = jdet(sbar)+jdet(zbar)+2 dot。
"""
import sympy as sp
import json

out = {}
L = sp.symbols('L')

# ---- S1/S2 (d=3, 一般 w1=(t1,t2)) --------------------------------------
w0, t1, t2 = sp.symbols('w0 t1 t2', real=True)
w = sp.Matrix([w0, t1, t2])
tau2 = t1**2 + t2**2
J = sp.diag(1, -1, -1)
jdet = w0**2 - tau2
P = 2*w*w.T - jdet*J
cp = sp.expand(P.charpoly(L).as_expr())
q = sp.expand((L - (w0**2 + tau2))**2 - 4*w0**2*tau2)
lin = L - (w0**2 - tau2)
out['charpoly_d3_equals_predicted'] = sp.simplify(sp.expand(cp - q*lin)) == 0
out['charpoly_d3_factored'] = str(sp.factor(cp))
out['P_even_in_w'] = sp.simplify(P - (2*(-w)*(-w).T - jdet*J)) == sp.zeros(3, 3)

# 2x2 块の固有値が (w0+-tau)^2 であること: tau^2 の平方に閉じる
eigs2 = sp.solve(sp.Eq(q, 0), L)
out['block_eigs'] = sorted(str(sp.simplify(sp.expand(e))) for e in eigs2)

# d=4 退化例 w1=(t,0,0) で固有値多重度を確認
w0b, tb = sp.symbols('w0b tb', real=True)
w4 = sp.Matrix([w0b, tb, 0, 0])
P4 = 2*w4*w4.T - (w0b**2 - tb**2)*sp.diag(1,-1,-1,-1)
out['d4_eigs'] = sorted(str(x) for x in P4.eigenvals())
# S2: d=2 では固有値は平方のみ → jdet<0 でも PSD
w0c, tc = sp.symbols('w0c tc', real=True)
P2 = 2*sp.Matrix([w0c,tc])*sp.Matrix([w0c,tc]).T - (w0c**2-tc**2)*sp.diag(1,-1)
out['d2_eigs'] = sorted(str(x) for x in P2.eigenvals())

# ---- S4 (d=3) ----------------------------------------------------------
w0s, a1, a2 = sp.symbols('w0s a1 a2', real=True)
w1v = sp.Matrix([a1, a2])
wsv = sp.Matrix([w0s, a1, a2])
Jsv = sp.diag(1, -1, -1)
jds = w0s**2 - (a1**2 + a2**2)
Psv = 2*wsv*wsv.T - jds*Jsv
A = sp.zeros(3, 3)
A[0, 0] = w0s
A[0, 1:] = w1v.T
A[1:, 0] = w1v
A[1:, 1:] = sp.eye(2) + (w1v*w1v.T)/(1 + w0s)
out['A_symmetric'] = sp.simplify(A - A.T) == sp.zeros(3, 3)
# 注意: A^2 = P(w) は jdet(w)=1 の正規化点でのみ成立 (NT 構成では wbar がこれ)。
# 無制約では A^2 - P(w) = (1-jdet(w))·[0,w1^T;w1,...]/(1+w0) の残差が出る (実測)。
R = sp.simplify(sp.expand(A*A - Psv))
out['A2_eq_Pw_on_jdet1_note'] = ('subs-only reduction fails to close even powers of w0s; '
                                 'see A2_eq_Pw_hyperbolic_param for the conclusive check')
out['A2_residual_free'] = sp.simplify(sp.factor(R[0, 1] * (1 + w0s) / (1 - (w0s**2 - a1**2 - a2**2))) - a1) == 0
out['JAJ_is_Ainv_on_jdet1_note'] = 'see JAJ_is_Ainv_hyperbolic_param'
out['detA_on_jdet1'] = str(sp.simplify(A.det().subs(w0s**2, 1 + a1**2 + a2**2)))
out['detA_general'] = str(sp.simplify(sp.factor(A.det())))
# 拘束多様体 jdet(w)=1 上の大域パラメータ化 w=(cosh a, sinh a cosφ, sinh a sinφ)
# で A^2=P(w), JAJ=A^{-1} を完全検証 (代入-only では w0 の偶幂還元が効かず false になるため)。
aa, phi = sp.symbols('a phi', real=True)
Aw = sp.Matrix([sp.cosh(aa), sp.sinh(aa)*sp.cos(phi), sp.sinh(aa)*sp.sin(phi)])
jdw = sp.simplify(Aw[0]**2 - Aw[1]**2 - Aw[2]**2)
Pw = 2*Aw*Aw.T - jdw*Jsv
A2 = sp.zeros(3, 3)
A2[0, 0] = Aw[0]
Aw1 = sp.Matrix([Aw[1], Aw[2]])
A2[0, 1:] = Aw1.T
A2[1:, 0] = Aw1
A2[1:, 1:] = sp.eye(2) + (Aw1*Aw1.T)/(1 + Aw[0])
out['A2_eq_Pw_hyperbolic_param'] = sp.simplify(sp.trigsimp(A2*A2 - Pw)) == sp.zeros(3, 3)
out['JAJ_is_Ainv_hyperbolic_param'] = sp.simplify(sp.trigsimp(Jsv*A2*Jsv*A2 - sp.eye(3))) == sp.zeros(3, 3)

# ---- S5: NT identity ----------------------------------------------------
sb0, sb1, sb2, zb0, zb1, zb2 = sp.symbols('sb0 sb1 sb2 zb0 zb1 zb2', real=True)
dot = sb0*zb0 + sb1*zb1 + sb2*zb2          # 素のユークリッド内積 (コードの dot)
gam = sp.symbols('gamma', positive=True)
x0 = sb0 + zb0
x1 = sb1 - zb1
x2 = sb2 - zb2
num = sp.expand(x0**2 - x1**2 - x2**2)
# 主張: num = (jdet(sbar)) + (jdet(zbar)) + 2*dot
num_pred = (sb0**2 - sb1**2 - sb2**2) + (zb0**2 - zb1**2 - zb2**2) + 2*dot
out['NT_numerator_identity'] = sp.simplify(sp.expand(num - num_pred)) == 0
# jdet(sbar)=jdet(zbar)=1 → num = 2+2 dot; 4 gam^2 = 2(1+dot) → jdet(wbar)=1
jdet_wbar = sp.simplify((num_pred.subs({sb0**2: 1+sb1**2+sb2**2, zb0**2: 1+zb1**2+zb2**2})) / (4*gam**2))
jdet_wbar = sp.simplify(jdet_wbar.subs(gam**2, (1 + dot)/2))
out['NT_jdet_wbar_eq_1'] = sp.simplify(jdet_wbar - 1) == 0

# ---- S3: jdet(wbar)=1 のとき lambda_min, kappa ---------------------------
# spec = {(w0+t)^2, (w0-t)^2, 1^{d-2}}, (w0-t)=1/(w0+t)
out['lambda_min_W2'] = 'eta^2*(wbar0-|wbar1|)^2 (=eta^2/(wbar0+|wbar1|)^2 when jdet(wbar)=1)'
out['kappa_W2'] = '((wbar0+t)/(wbar0-t))^2 = (wbar0+t)^4 when jdet(wbar)=1'

print(json.dumps(out, indent=2, ensure_ascii=False))
