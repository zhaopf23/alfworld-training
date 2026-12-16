"""Exercise the real pinned simulator and Java index without allocating GPUs."""
import os
from pathlib import Path
import sys
import tempfile
from pilot import SHOP, check_shop, require, stage, verify_source

src = Path(sys.argv[1]).resolve()
verify_source(src)
check_shop(src)
with tempfile.TemporaryDirectory() as tmp:
    os.environ['WS_RUN'] = tmp
    shop = stage(src, Path(tmp))/SHOP
    sys.path.insert(0, str(shop))
    from envs import Sessions
    data = shop/'webshop/data'
    options = dict(observation_mode='text', num_products=None, human_goals=False,
                   file_path=str(data/'items_shuffle_1000.json'),
                   attr_path=str(data/'items_ins_v2_1000.json'))
    env = Sessions(0, 1, 8, True, options)
    server = env.envs[0].unwrapped.server
    n = len(server.all_products)
    require(server.search_engine.num_docs == n, 'Lucene document count differs from catalog')
    obs, _ = env.reset()
    require(len(set(obs)) == 1, 'different initial pages')
    title = server.all_products[0]['Title']
    query = ' '.join(title.split()[:6])
    _, _, _, infos = env.step([f'search[{query}]']*8)
    choices = infos[0]['available_actions']['clickables']
    asin = next(v for v in choices if v.upper() in server.product_item_dict)
    env.step([f'click[{asin}]']*8)
    _, rewards, dones, infos = env.step(['click[buy now]']*8)
    require(all(dones) and len(set(i['task_score'] for i in infos)) == 1, 'session mismatch')
    require(all(r == (10. if i['task_score'] == 1 else 0.) for r, i in zip(rewards, infos)), 'reward')
    print('PASS: catalog, search, item, checkout, scoring for eight sessions', n)
    env.close()
