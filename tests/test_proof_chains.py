# SPDX-License-Identifier: MIT
"""Regression tests for shared-exponent Pocklington chains and base retries."""
import argparse,json,subprocess,tempfile
from pathlib import Path
import sympy
p=argparse.ArgumentParser();p.add_argument('--exe',required=True);p.add_argument('--output',required=True);o=p.parse_args()
root=Path(__file__).resolve().parents[1];rows=[]
def run(expr,extra=(),status=None):
    r=subprocess.run([o.exe,'--expr',expr,'--algorithm','pocklington','--verify','--json',*extra],text=True,capture_output=True,timeout=60)
    assert r.returncode in (0,1,3),(expr,r.stderr)
    result=json.loads(r.stdout)
    if status:assert result['status']==status,(expr,result,r.stderr)
    rows.append({'expression':expr,'result':result,'stderr':r.stderr})
for n in [1009,1013,10007,65537,2147483647,3221225473]:
    assert sympy.isprime(n)
    run(str(n),status='PRIME')
for expr in ['11!+1','73!+1','12!/6+1','14!/2+1','17!+1']:
    # Compute fixtures independently; this suite explicitly exercises factorial quotients.
    import math
    parts=expr.split('!');v=math.factorial(int(parts[0]));tail=parts[1]
    if '/' in tail:v//=int(tail[1:].split('+')[0])
    v+=1
    run(expr);assert (rows[-1]['result']['status']=='PRIME')==bool(sympy.isprime(v)),(expr,rows[-1])
for n in [1009*1013,1013*1019,3215031751,341550071728321]:
    assert not sympy.isprime(n)
    run(str(n));assert rows[-1]['result']['status'] not in ['PRIME','PRP','PRIME_ASSUMING_HELPERS']
for level in [5,6,7]:run((root/'examples'/f'rgfp-p{level:02d}.txt').read_text().strip(),status='PRIME')
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'helpers.txt';f.write_text('- '+(root/'examples'/'rgfp-p05.txt').read_text())
    expr=(root/'examples'/'rgfp-p06.txt').read_text().strip()
    run(expr,['--factors',str(f),'--trust-helpers'],'PRIME_ASSUMING_HELPERS')
    run(expr,['--factors',str(f),'--prove-helpers'],'PRIME')
assert 'Pocklington base=' in rows[0]['stderr'],rows[0]
Path(o.output).write_text(json.dumps({'status':'PASS','cases':len(rows),'records':rows},indent=2))
print(json.dumps({'status':'PASS','cases':len(rows)}))
