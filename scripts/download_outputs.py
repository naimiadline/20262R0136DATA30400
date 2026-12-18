#!/usr/bin/env python
"""Download the saved pipeline outputs (Steps 0-6) and trained checkpoints from Google Drive.

They go to <data_dir>/stepN_outputs/. The four competition data files are NOT downloaded:
place catalog.json, train_gold.json, test_queries.json and category_taxonomy.txt in <data_dir> yourself.

Shared folder: https://drive.google.com/drive/folders/1dMjM2Et9n1OX0sVujbe4v7Om8bMeXuGr
"""
import argparse, os, sys

FOLDERS = {   # Google Drive folder IDs of bigdata_final/data/stepN_outputs
    'step0_outputs': '1ac9ougNn4HbW9dEwMV0hXRsCfLIgMC5C',
    'step1_outputs': '11cFYSVlPCmvpdSn5JgkAC8qsCmVe5_dS',
    'step2_outputs': '1KZ66iQ15-Nijf8P1w6Dc4bROv8f-iNtX',
    'step3_outputs': '1heCwNGWASMomfIjfTz54c9lJdL5aPWKk',
    'step4_outputs': '12XJztPZm-wSDIxfV823nbUjwqm6EPYVI',
    'step5_outputs': '18Cvph6m15X3lT9QgwcF-7gpkskvMiNT7',
    'step6_outputs': '1bARoejTIoPPtpN-SV_V6temuKtt5Llna',
}

p = argparse.ArgumentParser()
p.add_argument('--data_dir', default='data')
p.add_argument('--steps', nargs='*', default=list(FOLDERS), help='subset of folders to download')
args = p.parse_args()

try:
    import gdown
except ImportError:
    os.system(f'{sys.executable} -m pip install -q -U gdown'); import gdown

os.makedirs(args.data_dir, exist_ok=True)
for name in args.steps:
    out = os.path.join(args.data_dir, name)
    if os.path.isdir(out) and os.listdir(out):
        print(f'{name}: already present, skipping (delete the folder to re-download)'); continue
    print(f'--- downloading {name}')
    files = gdown.download_folder(id=FOLDERS[name], output=out, quiet=False, use_cookies=False)
    if not files:
        sys.exit(f'Download of {name} failed. Open the shared folder link in a browser, download '
                 f'bigdata_final/data/{name} manually and place it at {out}.')
print('done. Contents:', sorted(os.listdir(args.data_dir)))
