# SPDX-License-Identifier: MIT
"""Same dense repeated-square workload, CUDA vs Boost vs independent GMP."""
import argparse, json, subprocess, time, hashlib
from pathlib import Path
import gmpy2
p=argparse.ArgumentParser();p.add_argument('--exe',required=True);p.add_argument('--output',required=True);p.add_argument('--backends',default='cpu,cuda');p.add_argument('--only-bits',type=int);a=p.parse_args()
root=Path(__file__).resolve().parents[1];rows=[]
for bits,count in [(1024,128),(8192,128),(65536,128),(262144,64),(2019977,32),(3321925,8)]:
    if a.only_bits and bits!=a.only_bits:continue
    if bits==2019977:
        path=root/'examples'/'rgfp-p19.txt';n=gmpy2.mpz(1)
        for k in [2,2,10,96,2,60,170,1870,1056,5010,1680,2380,58764,50352,25370,135704,599098,124812,1721592]:n=(k*n)**2+1
        options=['--file',str(path)]
    elif bits==3321925:
        path=root/'examples'/'large-gfn.txt'
        base=path.read_text().split('^')[0];n=gmpy2.mpz(base)**8192+1
        options=['--file',str(path)]
    else:
        n=gmpy2.mpz(2)**bits-159;options=['--expr',f'2^{bits}-159']
    ref=n//3;t=time.perf_counter()
    for _ in range(count):ref=ref*ref%n
    gmp_time=time.perf_counter()-t
    expected=int(ref)
    for backend in a.backends.split(','):
        cmd=[a.exe,*options,'--benchmark','--iterations',str(count),'--backend',backend,'--quiet']
        result=subprocess.run(cmd,text=True,capture_output=True,timeout=300)
        if result.returncode:raise RuntimeError(result.stderr)
        r=json.loads(result.stdout)
        assert int(r.pop('residue_hex'),16)==expected,(bits,backend)
        r['gmp_ms_per_square']=1000*gmp_time/count;r['independent_gmp_match']=True
        r['residue_sha256_le']=hashlib.sha256(expected.to_bytes((expected.bit_length()+7)//8,'little')).hexdigest()
        rows.append(r);print(json.dumps(r),flush=True)
        Path(a.output).write_text(json.dumps({'workload':'x=N//3; repeat x=x*x mod N; timing includes residue import/export, excludes engine construction','rows':rows},indent=2))
