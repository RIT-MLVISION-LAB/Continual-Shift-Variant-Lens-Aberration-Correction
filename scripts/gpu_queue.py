"""
Run a queue of training configs over a set of GPUs, one run per GPU. As soon
as a GPU frees up it takes the next config, so waves schedule themselves.

Run from restormer/ (configs use paths relative to it). Each run's console goes to
logs/queue/<config name>.out; BasicSR's own log and checkpoints go to
experiments/<name>/ as usual. A run that was interrupted resumes on relaunch
(train.py auto-resumes from experiments/<name>/training_states/).

    cd restormer
    nohup python ../scripts/gpu_queue.py --gpus 0 1 2 3 --configs \
        ../configs/defocus/full/F_Expert_f4_Restormer.yml \
        ../configs/defocus/pilot/P_Expert_f4_Restormer.yml \
        ../configs/defocus/pilot/P_Expert_f8_Restormer.yml \
        ../configs/defocus/pilot/P_Expert_f0_Restormer.yml \
        ../configs/defocus/pilot/P_Expert_f3_Restormer.yml \
        > logs/queue.out 2>&1 &
"""
import argparse
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', nargs='+', required=True)
    ap.add_argument('--configs', nargs='+', required=True)
    ap.add_argument('--log-dir', default='logs/queue')
    args = ap.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([os.path.join(ROOT, 'restormer'), ROOT, env.get('PYTHONPATH', '')])
    queue = list(args.configs)
    running = {}  # gpu -> (Popen, cfg, t0)
    while queue or running:
        for gpu in args.gpus:
            if gpu in running:
                p, cfg, t0 = running[gpu]
                if p.poll() is None:
                    continue
                print(f'[{time.strftime("%H:%M:%S")}] GPU {gpu} finished {cfg} '
                      f'(exit {p.returncode}, {(time.time() - t0) / 3600:.2f} h)', flush=True)
                del running[gpu]
            if queue:
                cfg = queue.pop(0)
                name = os.path.splitext(os.path.basename(cfg))[0]
                out = open(os.path.join(args.log_dir, name + '.out'), 'a')
                p = subprocess.Popen(['python', 'basicsr/train.py', '-opt', cfg],
                                     env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdout=out, stderr=subprocess.STDOUT)
                running[gpu] = (p, cfg, time.time())
                print(f'[{time.strftime("%H:%M:%S")}] GPU {gpu} started {cfg}', flush=True)
        time.sleep(30)
    print('queue empty', flush=True)


if __name__ == '__main__':
    main()
