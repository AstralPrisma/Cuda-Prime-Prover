# SPDX-License-Identifier: MIT
"""Independent factor-map regression tests, including the user's two candidates."""
import argparse,json,subprocess,time,math
from pathlib import Path
import gmpy2
p=argparse.ArgumentParser();p.add_argument('--exe',required=True);p.add_argument('--output',required=True);p.add_argument('--full-user-test',action='store_true');p.add_argument('--reference-pfgw');a=p.parse_args()
exe=str(Path(a.exe).resolve());root=Path(__file__).resolve().parents[1]
records=[]
def plan(expr,expected,side='minus',budget=2000):
    started=time.perf_counter()
    r=subprocess.run([exe,'--expr',expr,'--plan','--analysis-budget-ms',str(budget)],text=True,capture_output=True,timeout=60)
    assert r.returncode==0,(expr,r.stderr)
    data=json.loads(r.stdout);factors=data[side]['factors']
    got={int(f['value']):f['exponent'] for f in factors}
    assert got==expected,(expr,got,expected)
    assert all(f['proven'] and not f['assumed'] for f in factors)
    assert data[side]['complete'] and data[side]['unfactored_bits']==1
    records.append({'expression':expr,'result':data,'wall_seconds':time.perf_counter()-started})
plan('2385^2386*2386^2387+1',{2:2387,3:4772,5:2386,53:2386,1193:2387})
plan('8670^8671*8671^8672+1',{2:8671,3:8671,5:8671,17:17342,13:8672,23:8672,29:8672})
assert records[-1]['result']['selected']=='pocklington'
plan('8670^8671*8671^8672-1',{2:8671,3:8671,5:8671,17:17342,13:8672,23:8672,29:8672},'plus')
plan('8670^8671*8671^8672+1',{2:8671,3:8671,5:8671,17:17342,13:8672,23:8672,29:8672},budget=0)
plan('(pow(6,20)/3^20)+1',{2:20})
plan('(6^20*9^30/3^10)+1',{2:20,3:70})
plan('(-3)^10-1',{3:10},'plus')
plan('50!/49!+1',{2:1,5:2})
plan('29#/19+1',{2:1,3:1,5:1,7:1,11:1,13:1,17:1,23:1,29:1})
plan('(10007*10009)^128+1',{10007:128,10009:128})
plan('3^0*5^17+1',{5:17})
# No expression tree: exercise the accelerated prime-power valuation fallback.
plan(str(3**1000*17**200+1),{3:1000,17:200})
for exponent in [1,2,3,4,7,8,9,15,16,17,31,32,33,127,128,129]:
    plan(str(3**exponent*5**3+1),{3:exponent,5:3})
# Explicit helpers must still be checked even when structural factoring succeeds.
work=root/'validation'/('factor-cases-'+str(time.time_ns()));work.mkdir(parents=True)
f=work/'bad.txt';f.write_text('- 7\n')
r=subprocess.run([exe,'--expr','10^100+1','--factors',str(f),'--trust-helpers','--plan'],capture_output=True,text=True)
assert r.returncode==2
if a.full_user_test:
    expr='8670^8671*8671^8672+1';N=gmpy2.mpz(8670)**8671*gmpy2.mpz(8671)**8672+1
    start=time.perf_counter()
    r=subprocess.run([exe,'--expr',expr,'--json','--output-cert',str(work/'user-candidate.json'),'--log',str(work/'user-candidate.log')],capture_output=True,text=True,timeout=900)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout);assert result['status']=='PRIME',result
    assert 'selected pocklington' in r.stderr
    native_wall=time.perf_counter()-start
    if a.reference_pfgw:
        start=time.perf_counter()
        reference=subprocess.run([a.reference_pfgw,'-tm','-q'+expr],cwd=work,capture_output=True,text=True,timeout=300)
        assert reference.returncode==0 and 'is prime!' in reference.stdout,(reference.returncode,reference.stdout,reference.stderr)
        records.append({'expression':expr,'full_result':result,'native_wall_seconds':native_wall,'independent_reference':'PFGW N-1 proof','pfgw_wall_seconds':time.perf_counter()-start,'pfgw_stdout':reference.stdout,'stderr':r.stderr})
    else:
        # Independently verify all selected Pocklington witnesses with GMP.
        import re
        F=gmpy2.mpz(1);start=time.perf_counter()
        groups={}
        for ev in result['evidence']:
            m=re.fullmatch(r'q=0x([0-9a-f]+) exponent=(\d+) a=(\d+)',ev);assert m,ev
            q=gmpy2.mpz(m[1],16);e=int(m[2]);base=int(m[3]);assert gmpy2.is_prime(q)
            groups.setdefault(base,[]).append((q,e))
        for base,fs in groups.items():
            Q=gmpy2.mpz(math.prod(q for q,e in fs));assert (N-1)%Q==0
            shared=gmpy2.powmod(base,(N-1)//Q,N)
            for q,e in fs:
                x=gmpy2.powmod(shared,Q//q,N)
                assert gmpy2.gcd(x-1,N)==1 and gmpy2.powmod(x,q,N)==1
                F*=q**e
        assert (N-1)%F==0 and F*F>N
        records.append({'expression':expr,'full_result':result,'native_wall_seconds':native_wall,'gmp_verification_seconds':time.perf_counter()-start,'stderr':r.stderr})
Path(a.output).write_text(json.dumps({'status':'PASS','cases':len(records)+1,'records':records},indent=2))
print(json.dumps({'status':'PASS','cases':len(records)+1,'last':{k:v for k,v in records[-1].items() if k not in ['stderr','result']}}))
