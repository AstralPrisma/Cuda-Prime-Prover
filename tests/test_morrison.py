"""Morrison integration regression and independent GMP evidence validation."""
import argparse, json, math, re, subprocess, time
from pathlib import Path
import gmpy2

p = argparse.ArgumentParser()
p.add_argument('--exe', required=True)
p.add_argument('--output', required=True)
p.add_argument('--backend', default='cuda')
p.add_argument('--large', action='store_true')
a = p.parse_args()
fixtures = [
    ('1009', 1009),
    ('1013', 1013),
    ('1129*2^1975-1', 1129 * 2**1975 - 1),
    ('357!/29-1', math.factorial(357)//29 - 1),
    ('93^112*112^93-1', 93**112 * 112**93 - 1),
    ('217*78^218-1', 217 * 78**218 - 1),
    ('1022117', 1009*1013),
    ('1032247', 1013*1019),
]
if a.large:
    fixtures = [('26951!/24341-1', math.factorial(26951)//24341-1)]
rows = []
for expr, ni in fixtures:
    cmd = [a.exe, '--expr', expr, '--algorithm', 'morrison', '--backend', a.backend,
           '--json', '--progress-interval', '10']
    if not a.large:
        cmd += ['--verify']
    t = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200 if a.large else 180)
    assert r.returncode in (0,1,3), (expr,r.stdout,r.stderr)
    result = json.loads(r.stdout)
    n = gmpy2.mpz(ni)
    probable = bool(gmpy2.is_prime(n))
    assert (result['status']=='PRIME') == probable, (expr,result,r.stderr)
    pairs = set()
    F = gmpy2.mpz(1)
    for line in result.get('evidence', []):
        m = re.fullmatch(r'q=0x([0-9a-f]+) exponent=(\d+) P=(-?\d+) Q=(-?\d+)', line)
        if not m:
            continue
        q, e, P, Q = int(m[1],16), int(m[2]), int(m[3]), int(m[4])
        assert gmpy2.is_prime(q)
        assert (n+1) % (gmpy2.mpz(q)**e) == 0
        assert gmpy2.gcd(2*Q*(P*P-4*Q), n)==1
        assert gmpy2.jacobi(P*P-4*Q,n)==-1
        assert gmpy2.gcd(gmpy2.lucasu_mod(P,Q,(n+1)//q,n),n)==1, (expr,q)
        pairs.add((P,Q))
        F *= gmpy2.mpz(q)**e
    if result['status']=='PRIME':
        assert len(pairs)==1, (expr,pairs)
        P,Q = next(iter(pairs))
        assert gmpy2.lucasu_mod(P,Q,n+1,n)==0
        assert (F-1)**2 > n
    rows.append({'expression':expr,'result':result,'stderr':r.stderr,
                 'independent_gmp_evidence':'PASS','wall_seconds':time.monotonic()-t})
    print(expr, result['status'], result['seconds'], 'GMP PASS', flush=True)
Path(a.output).write_text(json.dumps({'status':'PASS','cases':len(rows),'records':rows},indent=2),encoding='utf-8')
