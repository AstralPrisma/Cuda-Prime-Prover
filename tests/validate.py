# SPDX-License-Identifier: MIT
"""Independent GMP/SymPy validation; invokes only the requested local executable."""
import argparse, json, random, subprocess, tempfile, time, hashlib
from pathlib import Path
import gmpy2
import sympy

parser=argparse.ArgumentParser()
parser.add_argument('--exe',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('--large',action='store_true')
args=parser.parse_args()
exe=str(Path(args.exe).resolve()); root=Path(__file__).resolve().parents[1]
records=[]; rng=random.Random(20261104)
def call(*options,allowed=(0,),timeout=180):
    t=time.perf_counter()
    p=subprocess.run([exe,*map(str,options),'--quiet','--json'],capture_output=True,text=True,timeout=timeout)
    if p.returncode not in allowed:
        raise AssertionError((options,p.returncode,p.stdout,p.stderr))
    obj=json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
    records.append({'options':list(map(str,options)),'exit':p.returncode,'wall_seconds':time.perf_counter()-t,'result':obj,'stderr':p.stderr})
    return obj

def expression(depth=0):
    if depth>=3 or rng.random()<.25:
        n=rng.randrange(1,200); return str(n),n
    a,x=expression(depth+1);b,y=expression(depth+1)
    op=rng.choice(['+','-','*','^','/','%'])
    if op=='^': y=rng.randrange(0,5);b=str(y);z=x**y
    elif op=='+':z=x+y
    elif op=='-':z=x-y
    elif op=='*':z=x*y
    elif op=='/':
        if y==0:y=1;b='1'
        a=f'({a})*({b})';z=x
    else:
        y=abs(y) or 1;b=str(y);z=x%y
    return f'({a}){op}({b})',z

for _ in range(80):
    expr,n=expression();r=call('--expr',expr,'--eval','--print-value')
    assert int(r['value_hex'],16)==n,(expr,n,r)
parts=['11754128376394782080351','49360635999371658705159870633484377238553812244526','118442328862282459012925328173493478126787295998648192']
r=call('--file',root/'examples'/'wrapped-decimal.txt','--eval','--print-value')
assert int(r['value_hex'],16)==int(''.join(parts))+1
for slash in ['\\','\\\\']:
    r=call('--expr','123'+slash+'\n  456+1','--eval','--print-value')
    assert int(r['value_hex'],16)==123457
for expr in ['123 456','123\n456','123\\x','123\\\n']:
    call('--expr',expr,'--eval',allowed=(2,))
for expr in ['1/0','10/3','2^(-5)','2^^3','(1+2','2**3','0x','sqrt(4)','2^999999999999999999999','(-1)!']:
    call('--expr',expr,'--eval',allowed=(2,))
call('--expr','2^1024','--max-bits','1024','--eval',allowed=(2,))
for bits in [17,32,33,64,65,127,128,255,256,521,1024,2048,4096,16384,65536]:
    for kind in range(2):
        n=(rng.getrandbits(bits)|(1<<(bits-1))|1) if kind else (1<<bits)-1
        a=rng.getrandbits(min(bits+8,4096));e=rng.getrandbits(12)
        r=call('--expr',hex(n),'--pow',hex(a),str(e))
        assert int(r['residue_hex'],16)==int(gmpy2.powmod(a,e,n)),(bits,kind)
for n in [1009,10007,65537,2147483647,18446744073709551557,1009*1013,3215031751,341550071728321,3825123056546413051,(1<<127)-1]:
    r=call('--expr',str(n),'--algorithm','mr','--verify',allowed=(0,1))
    assert (r['status'] in ['PRIME','PRP'])==bool(sympy.isprime(n)),n
for expr,n,algorithm in [('3*2^30+1',3*2**30+1,'proth'),('2^31-1',2**31-1,'pocklington'),('2^31-1',2**31-1,'morrison'),('2^61-1',2**61-1,'morrison'),('2^127-1',2**127-1,'morrison')]:
    r=call('--expr',expr,'--algorithm',algorithm,'--verify')
    assert r['status']=='PRIME' and sympy.isprime(n),(expr,r)
for expr,selected in [('3*2^30+1','proth'),('2^127-1','morrison'),('1009','pocklington')]:
    r=call('--expr',expr,'--plan');assert r['selected']==selected,(expr,r)

with tempfile.TemporaryDirectory(prefix='cpprove-validation-') as tmp:
    f=Path(tmp)/'helpers.txt'
    q=(root/'examples'/'rgfp-p05.txt').read_text().strip()
    f.write_text('- '+q+'\n')
    for flag,status in [('--trust-helpers','PRIME_ASSUMING_HELPERS'),('--prove-helpers','PRIME')]:
        r=call('--file',root/'examples'/'rgfp-p06.txt','--factors',f,flag,'--algorithm','pocklington','--verify')
        assert r['status']==status,r
    r=call('--file',root/'examples'/'rgfp-p06.txt','--factors',f,'--prove-helpers','--verify')
    assert r['status']=='PRIME'
    f.write_text('+ 3\n- 2\n')
    r=call('--expr','101','--factors',f,'--plan');assert r['minus']['sufficient']
    for contents in ['+ 7\n','- 4\n','- nonsense\n','-2\n','2\n']:
        f.write_text(contents)
        call('--expr','101','--factors',f,'--plan',allowed=(2,))

coeff=[2,2,10,96,2,60,170,1870,1056,5010,1680,2380,58764,50352,25370,135704,599098,124812,1721592]
n=gmpy2.mpz(1)
for level,k in enumerate(coeff,1):
    n=(n*k)**2+1
    r=call('--file',root/'examples'/f'rgfp-p{level:02d}.txt','--eval','--print-value')
    assert int(r['value_hex'],16)==int(n),level
    # Store a digest instead of megabytes of output in the evidence JSON.
    records[-1]['result']['value_sha256_le']=hashlib.sha256(int(n).to_bytes((n.bit_length()+7)//8,'little')).hexdigest()
    del records[-1]['result']['value_hex']
    if level<=7:
        r=call('--file',root/'examples'/f'rgfp-p{level:02d}.txt','--algorithm','prove','--verify')
        assert r['status']=='PRIME' and gmpy2.is_prime(n),level
if args.large:
    base=gmpy2.mpz('117541283763947820803514936063599937165870515987063348437723855381224452611844232886228245901292532817349347812678729599864')
    large=base**8192+1
    r=call('--file',root/'examples'/'large-gfn.txt','--eval','--print-value',timeout=300)
    assert int(r['value_hex'],16)==large
    records[-1]['result']['value_sha256_le']=hashlib.sha256(int(large).to_bytes((large.bit_length()+7)//8,'little')).hexdigest()
    del records[-1]['result']['value_hex']
    r=call('--file',root/'examples'/'large-gfn.txt','--factors',root/'examples'/'large-gfn.factors.txt','--trust-helpers','--plan')
    assert r['selected']=='pocklington' and r['minus']['sufficient']
    assert any(f['exponent']==8192 and f['helper'] for f in r['minus']['factors'])
    r=call('--expr','(2^2097152-1)*(2^2097152+1)','--pow','(2^2097152-1)*(2^2097152+1)-1','2',timeout=300)
    assert r['residue_hex']=='1'
    r=call('--file',root/'examples'/'rgfp-p19.txt','--pow','123456789','65537',timeout=300)
    assert int(r['residue_hex'],16)==int(gmpy2.powmod(123456789,65537,n))
    records[-1]['result']['residue_sha256']=hashlib.sha256(bytes.fromhex(('0' if len(r['residue_hex'])%2 else '')+r['residue_hex'])).hexdigest()
    del records[-1]['result']['residue_hex']
    r=call('--file',root/'examples'/'rgfp-p19.txt','--factors',root/'examples'/'rgfp-p19.factors.txt','--trust-helpers','--plan',timeout=120)
    assert r['selected']=='pocklington' and r['minus']['sufficient']
Path(args.output).write_text(json.dumps({'status':'PASS','cases':len(records),'gmpy2':gmpy2.version(),'records':records},indent=2),encoding='utf-8')
print(json.dumps({'status':'PASS','cases':len(records)}))
