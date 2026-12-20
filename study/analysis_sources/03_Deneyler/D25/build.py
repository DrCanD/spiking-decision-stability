"""Build the two native libraries with a local Zig or GCC-compatible compiler."""
from pathlib import Path
import os,subprocess,shutil,argparse,tempfile
HERE=Path(__file__).resolve().parent
args=argparse.ArgumentParser()
args.add_argument('--zig',help='Path to a local Zig executable')
args.add_argument('--cc',help='Path to a GCC-compatible compiler')
flags=args.parse_args()
zig=flags.zig or (shutil.which('zig') if not flags.cc else None)
cc=[zig,'cc'] if zig else [flags.cc or os.environ.get('CC','cc')]
opts=['-O3','-std=c11','-ffp-contract=off','-shared']
if os.name!='nt':opts+=['-fPIC']
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    env=os.environ.copy()
    env.update(ZIG_GLOBAL_CACHE_DIR=str(Path(tmp)/'global'),ZIG_LOCAL_CACHE_DIR=str(Path(tmp)/'local'),TMP=tmp,TEMP=tmp)
    for name in ('phase','reverse'):
        subprocess.run(cc+opts+[name+'.c','-o',name+'.dll'],cwd=HERE,check=True,env=env)
        print('Built',name+'.dll')
