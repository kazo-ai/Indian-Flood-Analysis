import html
import json
import pathlib
import re
import unicodedata as ud

records = json.loads(pathlib.Path('work/metadata.json').read_text())
dois = dict(line.split() for line in pathlib.Path('work/dois').read_text().splitlines())
fixed = {
    'alappuzhamcda': ('Shinov Paitonpatrick and Sajad Nabi Dar', 'Flood susceptibility mapping in the Alappuzha Coastal Lowland, Kerala, India using GIS and multi-criteria decision analysis', 2026, 'Discover Hazards', 2, 'Art. no. 58'),
    'mmflood': ('Fabio Montello and Edoardo Arnaudo and Claudio Rossi', 'MMFlood: A Multimodal Dataset for Flood Delineation From Satellite Imagery', 2022, 'IEEE Access', 10, '96774--96787'),
    'worldfloods': ('Gonzalo Mateo-Garcia and Joshua Veitch-Michaelis and Lewis Smith and Silviu Vlad Oprea and Guy Schumann and Yarin Gal and Atılım Güneş Baydin and Dietmar Backes', 'Towards global flood mapping onboard low cost satellites with machine learning', 2021, 'Scientific Reports', 11, 'Art. no. 7249'),
    'cawley': ('Gavin C. Cawley and Nicola L. C. Talbot', 'On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation', 2010, 'Journal of Machine Learning Research', 11, '2079--2107'),
    'sklearn': ('Fabian Pedregosa and Gaël Varoquaux and Alexandre Gramfort and Vincent Michel and Bertrand Thirion and Olivier Grisel and Mathieu Blondel and Peter Prettenhofer and Ron Weiss and Vincent Dubourg and Jake Vanderplas and Alexandre Passos and David Cournapeau and Matthieu Brucher and Matthieu Perrot and Édouard Duchesnay', 'Scikit-learn: Machine Learning in Python', 2011, 'Journal of Machine Learning Research', 12, '2825--2830'),
}
direct = {
    'cawley': 'https://jmlr.org/papers/v11/cawley10a.html',
    'sklearn': 'https://jmlr.org/papers/v12/pedregosa11a.html',
}
protected = 'Sentinel-1 Sen1Floods11 SAR Alappuzha Malda Kerala India GIS Bihar Assam Kosi Brahmaputra MMFlood FloodNet TerraSAR-X GMES Google Earth Engine MERIT Hydro Random Forests XGBoost CatBoost TabNet ROC PLOS MODIS SRTM ESA WorldCover OpenLandMap NDVI Scikit-learn Python RGB HYDRO CHIRPS'.split()
def tex(s):
    s = re.sub(r'<[^>]+>', '', html.unescape(str(s)))
    s = ' '.join(s.split())
    out = []
    for char in s:
        base, *marks = ud.normalize('NFD', char)
        commands = {'\u0300':r'\x60','\u0301':r"\'",'\u0302':r'\^','\u0303':r'\~',
                    '\u0308':r'\"','\u030c':r'\v ','\u0327':r'\c ','\u0304':r'\=',
                    '\u0306':r'\u ','\u0328':r'\k ','\u030a':r'\r ','\u030b':r'\H ',
                    '\u0307':r'\. '}
        commands['\u0300'] = chr(92) + chr(96)
        mapping = {'–':'--','—':'---','‐':'-','‑':'-','−':'-','’':"'",'‘':chr(96),
                   '“':chr(96)*2,'”':"''",'ı':r'{\i}', 'ø':r'{\o}', 'ł':r'{\l}', 'ß':r'{\ss}',
                   '&':r'\&','%':r'\%','_':r'\_','#':r'\#'}
        if marks:
            v = r'\i' if base == 'i' else base
            for m in marks:
                v = commands[m] + '{' + v + '}'
            out.append('{' + v + '}')
        else:
            out.append(mapping.get(base,base))
    return ''.join(out)

entries = {}
for key, doi in dois.items():
    if key in fixed:
        author, title, year, journal, volume, pages = fixed[key]
        kind = 'article'
        fields = dict(author=author,title=title,journal=journal,year=year,volume=volume)
        if pages.startswith('Art.'):
            fields['note'] = pages
        else:
            fields['pages'] = pages
    elif key in {'clay','sand'}:
        doi = '10.5281/zenodo.' + {'clay':'1476854','sand':'1476851'}[key]
        kind = 'misc'
        fields = dict(author='Tomislav Hengl', title=f'{key.capitalize()} content in % (kg / kg) at 6 standard depths (0, 10, 30, 60, 100 and 200 cm) at 250 m resolution', year=2018, howpublished='Zenodo data set, version v02')
    elif key == 'repo':
        kind = 'misc'
        fields = dict(author='{kazo-ai}', title='{Indian-Flood-Analysis}', howpublished='GitHub repository', note='Commit 6741012')
        direct[key] = 'https://github.com/kazo-ai/Indian-Flood-Analysis/tree/67410121a0fddc5ebab70061c880d30c61b2834b'
    elif 'message' not in records[key]:
        d = records[key]['data']['attributes']
        author = ' and '.join(a['familyName']+', '+a['givenName'].strip() if a.get('familyName') and a.get('givenName') else '{'+a['name']+'}' for a in d['creators'])
        kind = 'misc'
        fields = dict(author=author,title=d['titles'][0]['title'],year=d['publicationYear'])
        if key == 'catboost':
            fields['howpublished']='arXiv:1810.11363'
        else:
            fields['howpublished']=d['publisher']+', data set'
    else:
        d = records[key]['message']
        kind = 'inproceedings' if d['type']=='proceedings-article' or key=='tabnet' else 'article'
        author = ' and '.join(a['family']+', '+a['given'] for a in d['author'] if a.get('family') and a.get('given'))
        title = d['title'][0]
        if key == 'twi':
            title = title.split(' / ')[0]
            author = author.title()
        if key == 'xgb':
            title += ': A Scalable Tree Boosting System'
        if key == 'sentinel':
            title = 'GMES Sentinel-1 mission'
        if key == 'valavi':
            title = 'blockCV: An R package for generating spatially or environmentally separated folds for k-fold cross-validation of species distribution models'
        if key == 'sen1floods':
            title = 'Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1'
        year = d.get('published-print',d['published'])['date-parts'][0][0]
        if key in {'valavi','assam'}:
            year = {'valavi':2019,'assam':2023}[key]
        fields = dict(author=author,title=title,year=year)
        fields['booktitle' if kind=='inproceedings' else 'journal'] = d['container-title'][0]
        if d.get('volume'):
            fields['volume'] = d['volume']
        if d.get('issue'):
            fields['number'] = d['issue']
        if key == 'srtm':
            fields['note'] = 'Art. no. RG2004'
        elif d.get('article-number') or d.get('page') and '-' not in d['page']:
            fields['note'] = 'Art. no. ' + (d.get('article-number') or d['page'])
        elif d.get('page'):
            fields['pages'] = d['page'].replace('-', '--')
    if doi != '-':
        fields['doi'] = doi
    if key in direct:
        fields['url'] = direct[key]
    if key in {'catboost','modis','worldcover','clay','sand'}:
        fields['url'] = 'https://doi.org/' + doi
    body = []
    for field,value in fields.items():
        value = tex(value)
        if field == 'title':
            value = re.sub(r'\b(?:'+'|'.join(map(re.escape,protected+['Sen1Floods11','S1','blockCV','UTM','MOD13Q1','V061','SRTM','R','CV','SIN','USDA','MMFlood']))+r')\b',lambda m:'{'+m[0]+'}',value)
        body.append(f'  {field} = {{{value}}}')
    entries[key] = f'@{kind}{{{key},\n'+',\n'.join(body)+'\n}'
texfile = pathlib.Path('outputs/main.tex').read_text()
cited = list(dict.fromkeys(key for group in re.findall(r'\\cite\{([^}]+)\}',texfile) for key in group.split(',')))
assert set(cited) == set(entries), (set(cited)-set(entries),set(entries)-set(cited))
pathlib.Path('outputs/references.bib').write_text('% Metadata checked against Crossref, DataCite, publisher records, or dataset catalogs.\n\n'+'\n\n'.join(entries[key] for key in cited)+'\n',encoding='ascii')
print(len(cited), 'cited and matched entries')
