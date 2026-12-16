import json, glob, statistics as st, sys, os, re
base = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/oss/prefix-bench/results')
for tag in sorted(os.listdir(base)):
    d = {}
    for f in glob.glob(f'{base}/{tag}/*.json'):
        m = re.match(r'(.+)-(\d+)\.json', os.path.basename(f))
        j = json.load(open(f))
        d.setdefault(m.group(1), []).append(j)
    print(f'\n{tag}: ttft_all (s), median of rounds [min-max]; prompt tokens evaluated per request')
    print('| condition | ttft_all | vs stock | evaluated tokens per request (round 1) |\n| --- | ---: | ---: | --- |')
    ref = st.median(x['ttft_all_s'] for x in d.get('stock', [])) if 'stock' in d else None
    for c in ['stock', 'stock-kvu', 'stock-seq', 'ideal']:
        if c not in d: continue
        v = sorted(x['ttft_all_s'] for x in d[c]); med = st.median(v)
        toks = [r.get('prompt_n') for r in d[c][0]['requests']]
        print(f'| {c} | {med:.2f} [{v[0]:.2f}-{v[-1]:.2f}] | {(med/ref-1)*100:+.0f}% | {toks} |' if ref else f'| {c} | {med:.2f} | | {toks} |')
