# SPDX-License-Identifier: MIT
"""GMP differential checks around fused-transform boundaries and large inputs."""
import argparse,json,subprocess,time,random,hashlib
from pathlib import Path
import gmpy2
p=argparse.ArgumentParser();p.add_argument('--exe',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];work=root/'validation'/('ntt-cases-'+str(time.time_ns()));work.mkdir(parents=True)
random.seed(20261105);rows=[]
def invoke(exe,args):
 r=subprocess.run([exe,*map(str,args),'--quiet'],capture_output=True,text=True,timeout=240)
 assert r.returncode==0,(args,r.stderr)
 return json.loads(r.stdout)
for b in [4095,4096,4097,8191,8192,8193,16383,16384,16385,53554,65536,226880]:
 n=random.getrandbits(b)|(1<<(b-1))|1
 path=work/f'n-{b}.txt';path.write_text(hex(n))
 base=random.getrandbits(min(b,2048));exponent=random.randrange(2,4096)
 r=invoke(a.exe,['--file',path,'--pow',hex(base),exponent])
 assert int(r['residue_hex'],16)==int(gmpy2.powmod(base,exponent,n)),b
 rows.append({'bits':b,'powmod_gmp_match':True})
for expr in ['2^53554-159','2^226880-159']:
 n=(gmpy2.mpz(1)<<int(expr.split('^')[1].split('-')[0]))-159
 x=n//3
 for i in range(128):x=x*x%n
 pair={}
 for label,exe in [('baseline',a.baseline),('fused',a.exe)]:
  r=invoke(exe,['--expr',expr,'--benchmark','--iterations','128'])
  assert int(r.pop('residue_hex'),16)==int(x)
  pair[label]=r
 rows.append({'expression':expr,'benchmark':pair})
 print(json.dumps(rows[-1]),flush=True)
coeff=[2,2,10,96,2,60,170,1870,1056,5010,1680,2380,58764,50352,25370,135704,599098,124812,1721592]
n=gmpy2.mpz(1)
for k in coeff:n=(k*n)**2+1
r=invoke(a.exe,['--file',root/'examples'/'rgfp-p19.txt','--pow','123456789','131071'])
value=int(r['residue_hex'],16);assert value==gmpy2.powmod(123456789,131071,n)
rows.append({'input':'P19','powmod_gmp_match':True,'residue_sha256_le':hashlib.sha256(value.to_bytes((value.bit_length()+7)//8,'little')).hexdigest()})
n=gmpy2.mpz((root/'examples'/'large-gfn.txt').read_text().split('^')[0])**8192+1
r=invoke(a.exe,['--file',root/'examples'/'large-gfn.txt','--pow','-2','17'])
assert int(r['residue_hex'],16)==n-131072
rows.append({'input':'million-digit GFN','dense_negative_base_match':True})
r=invoke(a.exe,['--expr','(2^2097152-1)*(2^2097152+1)','--pow','(2^2097152-1)*(2^2097152+1)-1','2'])
assert r['residue_hex']=='1'
rows.append({'bits':4194304,'dense_maximum_match':True})
Path(a.output).write_text(json.dumps({'status':'PASS','cases':len(rows),'records':rows},indent=2))
print(json.dumps({'status':'PASS','cases':len(rows)}))
