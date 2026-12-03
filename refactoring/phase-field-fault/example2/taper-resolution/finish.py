"""Monitor the sequential run, recover unpublished old residuals, and render the comparison."""
import os
import subprocess
import sys
import time

from margins import HERE, WORK

def run(script,*actions):
    subprocess.run([sys.executable,'-B',str(HERE/script),*actions],check=True)

if __name__=='__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VTK_SMP_MAX_THREADS='1',
                      MPLCONFIGDIR='/tmp/granite-taper-plot')
    last_refresh=0.
    while not (WORK/'fine-late/exit').exists():
        for stage in ('coarse','fine'):
            marker=WORK/stage/'exit'
            if marker.exists() and marker.read_text().strip()!='0':
                raise RuntimeError(f'{stage} exited {marker.read_text().strip()}')
        status=subprocess.run(['systemctl','--user','is-active','granite-taper-comparison.service'],
                              capture_output=True,text=True)
        if status.stdout.strip() not in ('active','activating','reloading'):
            if (WORK/'fine-late/exit').exists(): break
            raise RuntimeError(f'Physical run service is {status.stdout.strip()}. Inspect solver.log.')
        if time.monotonic()-last_refresh>=1800:
            run('compare.py')
            last_refresh=time.monotonic()
        time.sleep(50)
    assert (WORK/'fine-late/exit').read_text().strip()=='0'
    run('compare.py')
    run('backfill.py','build','history-late','history-early')
    run('compare.py','--final')
