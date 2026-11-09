"""Map current tickers to EDGAR entity type and SIC code (from submissions.zip headers).

Output: data/processed/edgar/ticker_map.parquet with ticker, cik, entity_type, sic, sic_description, name.
Only the main CIK##########.json files are read (not the -submissions-NNN pagination files), and only the
header fields before "addresses". `tickers` lists current tickers only (see CLAUDE.md).
"""
import json
import re
import sys
import zipfile
from multiprocessing import Pool

import pandas as pd

RAW = 'data/raw/edgar/submissions.zip'
OUT = 'data/processed/edgar/ticker_map.parquet'
HEAD = re.compile(rb'^(\{.*?),"addresses"', re.S)


def read_chunk(names):
    rows = []
    with zipfile.ZipFile(RAW) as z:
        for n in names:
            with z.open(n) as f:
                head = f.read(4096)
            m = HEAD.match(head)
            if not m:
                continue
            d = json.loads(m.group(1) + b'}')
            for t in d.get('tickers') or []:
                rows.append((t.upper(), d['cik'], d.get('entityType'), d.get('sic'), d.get('sicDescription'),
                             d.get('name')))
    return rows


def main():
    with zipfile.ZipFile(RAW) as z:
        names = [n for n in z.namelist() if n.endswith('.json') and '-submissions-' not in n]
    chunks = [names[i:i + 5000] for i in range(0, len(names), 5000)]
    with Pool(16) as p:
        rows = [r for part in p.imap_unordered(read_chunk, chunks) for r in part]
    df = pd.DataFrame(rows, columns=['ticker', 'cik', 'entity_type', 'sic', 'sic_description', 'name'])
    df = df.sort_values(['ticker', 'entity_type']).drop_duplicates('ticker', keep='first')
    df.to_parquet(OUT, index=False)
    print(f'files={len(names):,} tickers={len(df):,}', df.entity_type.value_counts().to_dict(), file=sys.stderr)


if __name__ == '__main__':
    main()
