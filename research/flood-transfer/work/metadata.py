import concurrent.futures, json, pathlib, urllib.request, urllib.parse
def get(pair):
    key, doi = pair
    for url in [
        'https://api.crossref.org/works/' + urllib.parse.quote(doi, safe='/'),
        'https://api.datacite.org/dois/' + urllib.parse.quote(doi, safe='/')
    ]:
        for attempt in range(2):
            try:
                request = urllib.request.Request(url, headers={'User-Agent': 'IEEE manuscript bibliography metadata verification'})
                with urllib.request.urlopen(request, timeout=12) as response:
                    record = json.load(response)
                return key, record
            except Exception:
                pass
    return key, None
pairs = [line.split() for line in pathlib.Path('work/dois').read_text().splitlines()]
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    records = dict(pool.map(get, [pair for pair in pairs if pair[1] != '-']))
pathlib.Path('work/metadata.json').write_text(json.dumps(records))
for key, record in records.items():
    if not record:
        print(key, 'MISSING')
    elif 'message' in record:
        print(key, record['message']['title'][0])
    else:
        print(key, record['data']['attributes']['titles'][0]['title'])
