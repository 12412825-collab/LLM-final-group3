"""Stream the certified course corpus through CPU ingest/extraction/source audit.

This does not call a model, approve mathematical truth, allocate GPU, or train.
Candidate grouping is a separate stage after resource profiling and filtering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--policy',type=Path,default=ROOT/'config/policy_v1.json')
    a=p.parse_args();policy=json.loads(a.policy.read_text(encoding='utf-8'))
    if not a.input.is_file():raise SystemExit('Certified input file not found')
    a.input=a.input.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    is_zip=a.input.suffix.lower()=='.zip'
    expected=policy['course_archive_sha256'] if is_zip else policy['course_member_sha256']
    task_env=os.environ.copy();task_env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+task_env.get('PYTHONPATH','')
    ingest=['sta324_data','ingest','--input',str(a.input),'--expected-sha256',expected,
            '--expected-member-sha256',policy['course_member_sha256'],'--out',str(a.out/'ingest')]
    if is_zip:ingest += ['--member',policy['course_member']]
    cmds=[ingest,
          ['sta324_data','extract','--documents',str(a.out/'ingest/documents.jsonl'),
           '--multientry','--out',str(a.out/'extract')],
          ['sta324_data','audit','--documents',str(a.out/'ingest/documents.jsonl'),'--candidates',str(a.out/'extract/candidates.jsonl'),'--out',str(a.out/'audit')]]
    receipt=[]
    for i,parts in enumerate(cmds,1):
        command = [sys.executable,'-m',*parts]
        run=subprocess.run(command,cwd=ROOT,env=task_env,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        log=a.out/f'{i:02d}-{parts[1]}.log';log.write_text(run.stdout,encoding='utf-8')
        receipt.append({'stage':parts[1],'argv':command,'exit_code':run.returncode,'log':str(log),
                        'log_sha256':hashlib.sha256(log.read_bytes()).hexdigest()})
        (a.out/'cpu_execution_receipt.json').write_text(json.dumps({
            'stages':receipt,'gpu_used':False,'mathematical_approval':False,'formal_training_release':False,
            'all_stages_pass':len(receipt)==len(cmds) and all(step['exit_code']==0 for step in receipt),
        },ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(f'{parts[1]}: exit {run.returncode}',flush=True)
        if run.returncode:print(run.stdout);raise SystemExit(run.returncode)
        if i==1:
            m=json.loads((a.out/'ingest/ingest.manifest.json').read_text(encoding='utf-8'))
            if (m['counts']['documents']!=policy['course_rows'] or
                    m['counts']['records_member_sha256']!=policy['course_member_sha256']):
                raise SystemExit('Certified corpus row count mismatch; original outputs preserved')


if __name__=='__main__':main()
