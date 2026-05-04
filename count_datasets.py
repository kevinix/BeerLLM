import json
from pathlib import Path
for name in ['beer_train.json','beer_val.json','beer_test.json']:
    p = Path(r'D:\BeerLLM\data\training') / name
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    print(f'{name}={len(data)}')
