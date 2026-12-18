#!/usr/bin/env python
"""Download the saved pipeline outputs (Steps 0-6) and trained checkpoints from Google Drive.

They go to <data_dir>/stepN_outputs/. The four competition data files are NOT downloaded:
place catalog.json, train_gold.json, test_queries.json and category_taxonomy.txt in <data_dir> yourself.

Shared folder: https://drive.google.com/drive/folders/1dMjM2Et9n1OX0sVujbe4v7Om8bMeXuGr

Google Drive sometimes refuses a file for a while when many files are fetched quickly
("Cannot retrieve the public link ... or have had many accesses"). Failed folders are retried
(already downloaded files are kept). Only Steps 2-5 are needed for the final submission; a failure
in the other folders is reported but does not stop the run.
"""
import argparse, os, sys, time

FOLDERS = {   # Google Drive folder IDs of bigdata_final/data/stepN_outputs
    'step0_outputs': '1ac9ougNn4HbW9dEwMV0hXRsCfLIgMC5C',
    'step1_outputs': '11cFYSVlPCmvpdSn5JgkAC8qsCmVe5_dS',
    'step2_outputs': '1KZ66iQ15-Nijf8P1w6Dc4bROv8f-iNtX',
    'step3_outputs': '1heCwNGWASMomfIjfTz54c9lJdL5aPWKk',
    'step4_outputs': '12XJztPZm-wSDIxfV823nbUjwqm6EPYVI',
    'step5_outputs': '18Cvph6m15X3lT9QgwcF-7gpkskvMiNT7',
    'step6_outputs': '1bARoejTIoPPtpN-SV_V6temuKtt5Llna',
}
REQUIRED = {'step2_outputs', 'step3_outputs', 'step4_outputs', 'step5_outputs'}   # used by reproduce_final.py
DONE_MARK = '.download_complete'

p = argparse.ArgumentParser()
p.add_argument('--data_dir', default='data')
p.add_argument('--steps', nargs='*', default=list(FOLDERS), help='subset of folders to download')
p.add_argument('--retries', type=int, default=4)
args = p.parse_args()

try:
    import gdown
except ImportError:
    os.system(f'{sys.executable} -m pip install -q -U gdown'); import gdown

def fetch(folder_id, out):
    try:
        return gdown.download_folder(id=folder_id, output=out, quiet=False, use_cookies=False, resume=True)
    except TypeError:   # older gdown without resume=
        return gdown.download_folder(id=folder_id, output=out, quiet=False, use_cookies=False)

os.makedirs(args.data_dir, exist_ok=True)
failed = []
for name in args.steps:
    out = os.path.join(args.data_dir, name)
    if os.path.exists(os.path.join(out, DONE_MARK)):
        print(f'{name}: already downloaded, skipping (delete the folder to re-download)'); continue
    ok = False
    for attempt in range(1, args.retries + 1):
        print(f'--- downloading {name} (attempt {attempt}/{args.retries})')
        try:
            ok = bool(fetch(FOLDERS[name], out))
        except Exception as e:      # gdown raises after trying every file; finished files stay on disk
            print(f'    {type(e).__name__}: {str(e).strip().splitlines()[-1] if str(e).strip() else e}')
        if ok:
            open(os.path.join(out, DONE_MARK), 'w').close(); break
        if attempt < args.retries:
            wait = 30 * attempt
            print(f'    Google Drive refused some files; retrying in {wait}s (finished files are kept)')
            time.sleep(wait)
    if not ok:
        failed.append(name)

if failed:
    msg = (f'Could not download: {failed}. Wait a few minutes and run the same command again, or download '
           f'bigdata_final/data/<folder> from the shared link in a browser and place it in {args.data_dir}/.')
    if REQUIRED & set(failed):
        sys.exit('ERROR: ' + msg)
    print('WARNING (not needed for the final submission): ' + msg)
print('done. Contents:', sorted(os.listdir(args.data_dir)))
