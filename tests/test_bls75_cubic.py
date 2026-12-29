# SPDX-License-Identifier: MIT
"""Independent validation for BLS75 cubic-root (Theorem 5 & Theorem 17/19) and additive AST common-factor extraction."""
import argparse, json, math, re, subprocess, tempfile, time
from pathlib import Path

try:
    import gmpy2
    HAS_GMPY2 = True
except ImportError:
    HAS_GMPY2 = False


def isqrt(n: int) -> int:
    return math.isqrt(n)


def is_square(x: int) -> bool:
    if x < 0:
        return False
    r = math.isqrt(x)
    return r * r == x


def jacobi(a: int, n: int) -> int:
    if HAS_GMPY2:
        return int(gmpy2.jacobi(a, n))
    a %= n
    s = 1
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            if (n & 7) in (3, 5):
                s = -s
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            s = -s
        a %= n
    return s if n == 1 else 0


def lucasu_mod(P: int, Q: int, k: int, n: int) -> int:
    if HAS_GMPY2:
        return int(gmpy2.lucasu_mod(P, Q, k, n))
    if k == 0:
        return 0
    if k == 1:
        return 1 % n
    # Binary Lucas (U_k, V_k, Q^k) mod n
    D = (P * P - 4 * Q) % n
    inv2 = (n + 1) // 2
    u, v, qk = 1 % n, P % n, Q % n
    for bit in bin(k)[3:]:
        u, v = (u * v) % n, (v * v - 2 * qk) % n
        qk = (qk * qk) % n
        if bit == "1":
            u_new = ((P * u + v) * inv2) % n
            v_new = ((D * u + P * v) * inv2) % n
            u, v = u_new, v_new
            qk = (qk * Q) % n
    return u


def verify_bls5_cert(N: int, result: dict):
    assert result["status"] == "PRIME", result
    assert "Theorem 5" in result["method"], result
    F1 = 1
    primes_seen = set()
    groups = {}
    for ev in result["evidence"]:
        m = re.fullmatch(r"q=0x([0-9a-f]+) exponent=(\d+) a=(\d+)", ev)
        if m:
            q = int(m[1], 16)
            e = int(m[2])
            a = int(m[3])
            assert q not in primes_seen, f"duplicate prime {q}"
            primes_seen.add(q)
            assert (N - 1) % (q ** e) == 0
            F1 *= q ** e
            groups.setdefault(a, []).append(q)
    assert F1 >= 2 and (F1 % 2 == 0), f"F1 must be even: {F1}"
    R1, rem = divmod(N - 1, F1)
    assert rem == 0 and math.gcd(F1, R1) == 1, "gcd(F1, R1) != 1"
    s, r = divmod(R1, 2 * F1)
    bound = (F1 + 1) * (2 * F1 * F1 + (r - 1) * F1 + 1)
    assert N < bound, "BLS75 Theorem 5 bound failed"
    assert s == 0 or not is_square(r * r - 8 * s), "BLS75 Theorem 5 discriminant is square"
    # Independently verify Pocklington witnesses for manageable sizes (<= 8192 bits)
    if N.bit_length() <= 8192:
        for a, qs in groups.items():
            assert pow(a, N - 1, N) == 1, (a, N)
            for q in qs:
                x = pow(a, (N - 1) // q, N)
                assert math.gcd(x - 1, N) == 1, (a, q)


def verify_bls19_cert(N: int, result: dict):
    assert result["status"] == "PRIME", result
    assert "Theorem 17/19" in result["method"], result
    F2 = 1
    primes_seen = set()
    pairs = set()
    qs_all = []
    for ev in result["evidence"]:
        m = re.fullmatch(r"q=0x([0-9a-f]+) exponent=(\d+) P=(-?\d+) Q=(-?\d+)", ev)
        if m:
            q = int(m[1], 16)
            e = int(m[2])
            P = int(m[3])
            Q = int(m[4])
            assert q not in primes_seen, f"duplicate prime {q}"
            primes_seen.add(q)
            assert (N + 1) % (q ** e) == 0
            F2 *= q ** e
            pairs.add((P, Q))
            qs_all.append(q)
    assert len(pairs) == 1, f"expected single Lucas sequence, got {pairs}"
    P, Q = next(iter(pairs))
    D = P * P - 4 * Q
    assert math.gcd(2 * Q * D, N) == 1
    assert jacobi(D, N) == -1
    assert F2 >= 4 and (F2 % 2 == 0), f"F2 must be even >=4: {F2}"
    R2, rem = divmod(N + 1, F2)
    assert rem == 0 and math.gcd(F2, R2) == 1, "gcd(F2, R2) != 1"
    s, r = divmod(R2, 2 * F2)
    b_pos = (F2 + 1) * (2 * F2 * F2 + (1 + r) * F2 - 1)
    b_neg = (F2 - 1) * (4 * F2 * F2 + (1 - r) * F2 + 1)
    assert N < min(b_pos, b_neg), "BLS75 Theorem 17/19 bound failed"
    assert s == 0 or not is_square(r * r + 8 * s), "Delta_plus is square"
    assert not is_square((2 * F2 - r) ** 2 + 8 * (s + 1)), "Delta_minus is square"
    if N.bit_length() <= 8192:
        assert lucasu_mod(P, Q, N + 1, N) == 0
        for q in qs_all:
            assert math.gcd(lucasu_mod(P, Q, (N + 1) // q, N), N) == 1, (P, Q, q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--skip-325k", action="store_true")
    a = ap.parse_args()
    exe = str(Path(a.exe).resolve())
    rows = []

    with tempfile.TemporaryDirectory(prefix="bls75-cubic-") as td:
        log_path = str(Path(td) / "test.log")

        def run_cmd(args, allowed=(0, 1, 3), timeout=300):
            t0 = time.perf_counter()
            r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
            dt = time.perf_counter() - t0
            assert r.returncode in allowed, (args, r.returncode, r.stdout, r.stderr)
            obj = json.loads(r.stdout.strip().splitlines()[-1])
            return r.returncode, obj, r.stderr, dt

        # 1. --plan additive common-factor extraction checks
        plan_cases = [
            ("10^325798+31622522613*10^162894+1", "bls5", "minus", {2: 162894, 5: 162894}, []),
            ("10^2000+1213121*10^997+1", "bls5", "minus", {2: 997, 5: 997}, ["--analysis-budget-ms", "0"]),
            ("10^2000+1213121*10^997+1", "pocklington", "minus", {2: 997, 5: 997, 3: 1, 47: 1, 101: 1}, []),
            ("1+10^2000+1213121*10^997", "bls5", "minus", {2: 997, 5: 997}, ["--analysis-budget-ms", "0"]),
            ("3*10^100+7*10^100+1", "pocklington", "minus", {2: 101, 5: 101}, []),
            ("10^121-100060001*10^56-1", "bls19", "plus", {2: 56, 5: 56}, []),
            ("10^241-1000000000242420000000001*10^108-1", "bls19", "plus", {2: 108, 5: 108}, []),
            ("2*5^500+1172*2*5^200-1", "bls19", "plus", {2: 1, 5: 200}, []),
            ("10^2718281-5*10^1631138-5*10^1087142-1", "bls19", "plus", {2: 1087142, 5: 1087143}, ["--max-bits", "10000000", "--analysis-budget-ms", "0"]),
        ]
        for expr, want_sel, side, want_sub, extra in plan_cases:
            rc, obj, err, dt = run_cmd(["--expr", expr, "--plan", *extra], allowed=(0,))
            assert obj["selected"] == want_sel, (expr, obj["selected"], want_sel)
            fmap = {int(f["value"]): f["exponent"] for f in obj[side]["factors"] if "value" in f}
            for q, e in want_sub.items():
                assert fmap.get(q) == e, (expr, side, fmap, want_sub)
            rows.append({"kind": "plan", "expr": expr, "selected": obj["selected"], "wall_s": round(dt, 4)})
            print(f"[PASS plan] {expr[:42]:<42} -> {obj['selected']} ({dt:.3f}s)", flush=True)

        # 2. Real BLS5 & BLS19 primes with --verify and independent Python/GMP certificate check!
        # 2001d palindrome: auto/prove upgrades to pocklington via 3*47*101; bls5 proves via 2-factor Theorem 5!
        p2001_expr = "10^2000+1213121*10^997+1"
        p2001_N = 10**2000 + 1213121 * 10**997 + 1
        for mode in ("auto", "prove"):
            rc, obj, err, dt = run_cmd(
                ["--expr", p2001_expr, "--mode", mode, "--backend", a.backend, "--verify", "--json", "--log", log_path],
                allowed=(0,),
            )
            assert obj["status"] == "PRIME", (mode, obj)
            rows.append({"kind": f"p2001_{mode}", "expr": p2001_expr, "status": obj["status"], "method": obj["method"], "wall_s": round(dt, 4)})
        rc, obj, err, dt = run_cmd(
            ["--expr", p2001_expr, "--mode", "bls5", "--backend", a.backend, "--verify", "--json", "--log", log_path],
            allowed=(0,),
        )
        verify_bls5_cert(p2001_N, obj)
        rows.append({"kind": "p2001_bls5", "expr": p2001_expr, "status": obj["status"], "method": obj["method"], "wall_s": round(dt, 4)})
        print(f"[PASS 2001d pal+verify] {p2001_expr} (auto/prove/bls5, {dt:.3f}s)", flush=True)

        bls5_primes = [
            ("10^400+1307*10^155+1", 10**400 + 1307 * 10**155 + 1),
        ]
        for expr, N in bls5_primes:
            for mode in ("auto", "prove", "bls5"):
                rc, obj, err, dt = run_cmd(
                    ["--expr", expr, "--mode", mode, "--backend", a.backend, "--verify", "--json", "--log", log_path],
                    allowed=(0,),
                )
                verify_bls5_cert(N, obj)
                rows.append({"kind": f"bls5_{mode}", "expr": expr, "status": obj["status"], "method": obj["method"], "wall_s": round(dt, 4)})
            print(f"[PASS BLS5+verify] {expr} (auto/prove/bls5, {dt:.3f}s)", flush=True)

        bls19_primes = [
            ("10^121-100060001*10^56-1", 10**121 - 100060001 * 10**56 - 1),
            ("10^241-1000000000242420000000001*10^108-1", 10**241 - 1000000000242420000000001 * 10**108 - 1),
            ("2*5^500+1172*2*5^200-1", 2 * 5**500 + 1172 * 2 * 5**200 - 1),
            ("10^400-31*10^155-1", 10**400 - 31 * 10**155 - 1),
        ]
        for expr, N in bls19_primes:
            for mode in ("auto", "prove", "bls17", "bls19"):
                rc, obj, err, dt = run_cmd(
                    ["--expr", expr, "--mode", mode, "--backend", a.backend, "--verify", "--json", "--log", log_path],
                    allowed=(0,),
                )
                verify_bls19_cert(N, obj)
                rows.append({"kind": f"bls19_{mode}", "expr": expr, "status": obj["status"], "method": obj["method"], "wall_s": round(dt, 4)})
            print(f"[PASS BLS19+verify] {expr} (auto/prove/bls17/bls19, {dt:.3f}s)", flush=True)

        # 3. Adversarial square-discriminant composites & below-cubic boundary cases!
        composites = [
            ("10^400+10000000001*10^195+1", "prove", False),
            ("10^400+10000000001*10^195+1", "bls5", False),
            ("10^325798+10000000001*10^162894+1", "prove", False),
            ("10000000077001460000011242*10^100+1000010000000223*10^50+1", "prove", True),
            ("10000000077001460000011242*10^100+1000010000000223*10^50+1", "bls5", True),
            ("10^400-9999999999*10^195-1", "prove", False),
            ("10^400-9999999999*10^195-1", "bls19", False),
            ("10^400+9999999999*10^195-1", "prove", False),
            ("10^400+9999999999*10^195-1", "bls19", False),
            ("10000000163001460000023798*10^100-999989999999983*10^50-1", "prove", True),
            ("10000000163001460000023798*10^100-999989999999983*10^50-1", "bls19", True),
            ("10000000008000490000000392*10^100+999990000000041*10^50-1", "prove", True),
            ("10000000008000490000000392*10^100+999990000000041*10^50-1", "bls19", True),
        ]
        for expr, mode, must_be_disc in composites:
            rc, obj, err, dt = run_cmd(
                ["--expr", expr, "--mode", mode, "--backend", a.backend, "--json", "--log", log_path],
                allowed=(1,),
            )
            assert obj["status"] == "COMPOSITE", (expr, mode, obj)
            if must_be_disc:
                assert any("square discriminant factor=" in ev for ev in obj["evidence"]), (expr, mode, obj)
            rows.append({"kind": "adversarial_composite", "expr": expr, "mode": mode, "status": obj["status"], "evidence": obj["evidence"], "wall_s": round(dt, 4)})
            print(f"[PASS composite reject] {expr} ({mode}) -> {obj['status']} {obj['evidence'][0]} ({dt:.3f}s)", flush=True)

        # Below-cubic (~31.65%): MUST be UNPROVEN in prove/bls5/bls19 and PRP in auto!
        below_cases = [
            ("10^190+3513*10^60+1", "prove", 3, "UNPROVEN"),
            ("10^190+3513*10^60+1", "bls5", 3, "UNPROVEN"),
            ("10^190+3513*10^60+1", "auto", 0, "PRP"),
            ("10^190-677*10^60-1", "prove", 3, "UNPROVEN"),
            ("10^190-677*10^60-1", "bls19", 3, "UNPROVEN"),
            ("10^190-677*10^60-1", "auto", 0, "PRP"),
        ]
        for expr, mode, want_rc, want_st in below_cases:
            rc, obj, err, dt = run_cmd(
                ["--expr", expr, "--mode", mode, "--backend", a.backend, "--json", "--log", log_path],
                allowed=(want_rc,),
            )
            assert obj["status"] == want_st, (expr, mode, obj)
            rows.append({"kind": "below_cubic", "expr": expr, "mode": mode, "status": obj["status"], "wall_s": round(dt, 4)})
            print(f"[PASS below-cubic] {expr} ({mode}) -> {obj['status']} ({dt:.3f}s)", flush=True)

        # 4. Headline 325,799-digit palindromic prime in auto & prove modes with --output-cert!
        if not a.skip_325k:
            expr325 = "10^325798+31622522613*10^162894+1"
            for mode in ("auto", "prove"):
                cert_file = str(Path(td) / f"cert_325k_{mode}.json")
                rc, obj, err, dt = run_cmd(
                    ["--expr", expr325, "--mode", mode, "--backend", a.backend, "--json",
                     "--output-cert", cert_file, "--log", log_path],
                    allowed=(0,),
                    timeout=600,
                )
                assert obj["status"] == "PRIME" and "Theorem 5" in obj["method"], (mode, obj)
                assert any("theorem=BLS75 Theorem 5" in ev for ev in obj["evidence"]), obj["evidence"]
                assert any("discriminant_check=r^2-8*s:nonsquare" in ev for ev in obj["evidence"]), obj["evidence"]
                assert Path(cert_file).exists() and json.loads(Path(cert_file).read_text().strip()) == obj
                rows.append({"kind": f"headline_325k_{mode}", "expr": expr325, "status": obj["status"],
                             "method": obj["method"], "seconds": obj["seconds"], "wall_s": round(dt, 3),
                             "evidence": obj["evidence"]})
                print(f"[PASS 325,799d PRIME!] {expr325} ({mode}) -> {obj['status']} in {obj['seconds']:.3f}s | {obj['method']}", flush=True)

    Path(a.output).write_text(json.dumps({"status": "PASS", "cases": len(rows), "records": rows}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "cases": len(rows)}))


if __name__ == "__main__":
    main()
