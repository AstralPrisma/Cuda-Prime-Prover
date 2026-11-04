# SPDX-License-Identifier: MIT
"""CLI integration tests for bounded stdout, durable evidence, and elapsed time."""
import argparse,json,re,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--exe',required=True);p.add_argument('--output',required=True);a=p.parse_args()
exe=Path(a.exe).resolve();root=Path(__file__).resolve().parents[1]
work=root/'validation'/('output-cases-'+str(time.time_ns()));work.mkdir(parents=True)
records=[]
def run(*args,code=0):
    result=subprocess.run([str(exe),*map(str,args)],cwd=work,text=True,capture_output=True,timeout=90)
    assert result.returncode==code,(args,result.returncode,result.stdout,result.stderr)
    records.append({'args':list(map(str,args)),'exit':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    return result
log=work/'logs'/'CudaPrimeProver.log'
def lines(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
r=run('--expr','11!+1','--algorithm','pocklington','--output-cert','evidence.json','--quiet')
assert r.stdout.startswith('PRIME |') and 'q=0x' not in r.stdout and len(r.stdout)<700
assert lines(log)==lines(work/'evidence.json') and lines(log)[0]['evidence']
r=run('--expr','1009*1013','--quiet',code=1)
assert r.stdout.startswith('COMPOSITE |') and len(lines(log))==2
r=run('--expr','11!+1','--algorithm','pocklington','--json','--quiet')
assert json.loads(r.stdout)==lines(log)[-1]
old=(work/'evidence.json').read_bytes()
r=run('--expr','11!+1','--output-cert','evidence.json',code=2)
assert (work/'evidence.json').read_bytes()==old and 'selected' not in r.stderr
run('--expr','11!+1','--log',work,code=2)
run('--expr','11!+1','--log','same.json','--output-cert','same.json',code=2)
inputfile=work/'input.txt';inputfile.write_text('11!+1\n')
run('--file',inputfile,'--log',inputfile,code=2)
assert inputfile.read_text()=='11!+1\n'
run('--expr','11!+1','--eval','--output-cert','wrong.json',code=2)
assert not (work/'wrong.json').exists()
batch=work/'batch.txt';batch.write_text('1009\n1013\n')
run('--batch',batch,'--output-cert','batch.jsonl','--quiet')
assert len(lines(work/'batch.jsonl'))==2
helper=work/'helper.txt';helper.write_text('- '+(root/'examples'/'rgfp-p05.txt').read_text())
r=run('--file',root/'examples'/'rgfp-p06.txt','--factors',helper,'--trust-helpers','--algorithm','pocklington','--progress-interval','0')
assert r.stdout.startswith('PRIME_ASSUMING_HELPERS |')
assert 'phase 1 [Pocklington root]' in r.stderr and 'phase 2 [Pocklington Fermat check]' in r.stderr,r.stderr
elapsed=[float(x) for x in re.findall(r'elapsed ([\d.]+) s, stage ETA',r.stderr)]
assert len(elapsed)>=2 and elapsed==sorted(elapsed),elapsed
assert 'q=0x' not in r.stdout
# User-reported performance regression candidate: same proof result, compact CLI.
started=time.perf_counter()
r=run('--expr','2385^2386*2386^2387+1','--output-cert','performance-candidate.json')
wall=time.perf_counter()-started
assert r.stdout.startswith('PRIME |') and len(r.stdout)<700
assert 'elapsed ' in r.stderr and 'stage ETA ' in r.stderr
Path(a.output).write_text(json.dumps({'status':'PASS','cases':len(records),'performance_candidate_wall_seconds':wall,'records':records},indent=2))
print(json.dumps({'status':'PASS','cases':len(records),'performance_candidate_wall_seconds':wall}))
