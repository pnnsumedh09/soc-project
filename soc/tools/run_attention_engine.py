#!/usr/bin/env python3
"""Root/PYNQ: load combined overlay, verify numerics/cache, run CPU/FPGA A/B."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from run_attn_passes import summarize

HERE=Path(__file__).resolve().parent
STEM='gemm_q4_f250_b64_o8_l16_sg_co16_bw_attn1'

def check_hashes():
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        checksum,name=line.split(None,1)
        p=HERE/name.lstrip('* ')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==checksum, f'Hash mismatch: {p}'

def frequency():
    x=int(Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text())
    assert 299000<=x<=301000, f'CPU must remain at 300 MHz, found {x} kHz'

def environment():
    env=dict(os.environ)
    for key in list(env):
        if key.startswith(('SOC_ATTN_','SOC_LLM_PROFILE','SOC_DECODE_PROFILE')):del env[key]
    env.update(SOC_GEMV='1',SOC_GEMV_BACKEND='fpga',SOC_GEMV_STRICT='1',SOC_SWIGLU='1',
        SOC_GEMV_OUTPUT_CACHEABLE='1',SOC_GEMV_TRACE='0',SOC_GEMV_PROFILE='0',SOC_GEMV_BANDWIDTH='0',
        SOC_GEMV_VERIFY='0',SOC_GEMV_STATS='1',SOC_ATTN_NEON_KQ='1',SOC_ATTN_NEON_VALUE='0',
        SOC_ATTN_REGISTER_VALUE='1',SOC_ATTN_REGISTER_KQ='1',SOC_ATTN_STAGE_KV='1',
        SOC_ATTN_PAIR_VALUE='1',SOC_ATTN_VECTOR_EXP='0',SOC_ATTN_PROFILE='0',SOC_ATTN_FPGA_VERIFY='0')
    return env

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--benchmark',action='store_true',help='After verification/A-B, run benchmark.py with attention off and on')
    args=parser.parse_args();assert args.model.is_file()
    assert os.geteuid()==0,'Run as root in the PYNQ environment'
    check_hashes();frequency()
    (HERE/'ATTENTION_VERIFIED').unlink(missing_ok=True)
    p=subprocess.run(['pgrep','-af','[l]lama-(server|cli)|[t]est-attention-board'],capture_output=True,text=True)
    assert p.returncode==1,'Stop existing inference processes first: '+p.stdout
    from pynq import Overlay,PL,Clocks
    overlay=Overlay(str(HERE/(STEM+'.bit')),download=True)
    assert overlay.is_loaded() and 249<Clocks.fclk0_mhz<251
    ip=overlay.ip_dict.get('attention_0');assert ip and int(ip['phys_addr'])==0xa0010000,overlay.ip_dict
    assert Path('/sys/class/fpga_manager/fpga0/state').read_text().strip()=='operating'
    print('Overlay:',PL.bitfile_name,'PL MHz:',Clocks.fclk0_mhz,flush=True)
    result=Path(tempfile.mkdtemp(prefix='attention-engine.',dir=HERE))
    print('RESULTS:',result,flush=True)
    env=environment()
    def run(cmd,path,settings):
        frequency()
        with path.open('w') as log:
            subprocess.run(['taskset','-c','0']+cmd,env=dict(env,**settings),stdout=log,stderr=subprocess.STDOUT,check=True)
        frequency()
    run([str(HERE/'test-attention-board')],result/'numerical.log',dict(SOC_ATTN_FPGA='1',SOC_ATTN_FPGA_VERIFY='1'))
    checks=(result/'numerical.log').read_text()
    assert 'ATTENTION BOARD NUMERICAL AND CACHE TESTS PASS' in checks
    assert re.search(r'soc_attention: calls=24 fallbacks=0 verified=24 ',checks),checks[-4000:]
    prompt='Explain how a compiler turns source code into a program. '*32
    cli=[str(HERE/'llama-cli-attention'),'-m',str(args.model),'-p',prompt,'-n','48','-c','1024','-b','512','-ub','8','-t','1','-tb','1','-fa','on','--temp','0','--seed','1','--single-turn']
    # Real-model verification precedes all timing runs. Any numerical failure aborts.
    verify=cli.copy();verify[verify.index('-n')+1]='8'
    run(verify,result/'model-verify.log',dict(SOC_ATTN_FPGA='1',SOC_ATTN_FPGA_VERIFY='1'))
    m=re.search(r'soc_attention: calls=(\d+) fallbacks=\d+ verified=(\d+)',(result/'model-verify.log').read_text())
    assert m and int(m[1])>0 and m[1]==m[2], 'Model did not exercise verified FPGA attention'
    lines=[]
    for index,mode in enumerate((0,1,1,0),1):
        out=result/f'{index}-fpga-{mode}';out.mkdir()
        print('Running',out.name,flush=True)
        run(cli,out/'cli.log',dict(SOC_ATTN_FPGA=str(mode),SOC_LLM_PROFILE='1',SOC_LLM_PROFILE_NODES='1',SOC_LLM_PROFILE_PATH=str(out/'layers.log')))
        if mode:
            assert re.search(r'soc_attention: calls=[1-9]',(out/'cli.log').read_text()),'No FPGA attention calls'
        lines.append(summarize(out))
        print(lines[-1],flush=True)
    (result/'summary.txt').write_text('\n\n'.join(lines)+'\nProfiled decode; not benchmark.py throughput.\n')
    (HERE/'ATTENTION_VERIFIED').write_text(json.dumps(dict(results=str(result),model=str(args.model.resolve()),model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())))
    print('SAVED RESULTS:',result,flush=True)
    if args.benchmark:
        for mode in ('0','1'):
            subprocess.run(['bash',str(HERE/'run_attention_benchmark.sh'),mode,str(args.model)],env=environment(),check=True)
if __name__=='__main__':main()
