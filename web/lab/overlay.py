"""Build static inspection models from local mod JARs and the matching vanilla client."""
import json
import sys
from pathlib import Path
from subprocess import check_output
from zipfile import ZipFile, ZIP_DEFLATED

mods, client, output = map(Path, sys.argv[1:])


def read_model(jar, name):
    return json.loads(jar.read(f'assets/travelersbackpack/models/block/{name}.json'))


with ZipFile(output, 'w', ZIP_DEFLATED) as overlay:
    for prefix in ('storagedelight', 'culturaldelights', 'travelersbackpack', 'rechiseled'):
        with ZipFile(next(mods.glob(f'{prefix}-*.jar'))) as jar:
            for path in jar.namelist():
                if not path.startswith(f'assets/{prefix}/'):
                    continue
                if path.endswith('.png.mcmeta') and prefix == 'rechiseled':
                    # Standalone previews have no connected neighbors.
                    meta = json.loads(jar.read(path))
                    if meta.get('fusion', {}).get('type') == 'connecting':
                        png = path.removesuffix('.mcmeta')
                        tile = check_output(['convert', 'png:-', '-crop', '16x16+0+0', '+repage', 'png:-'], input=jar.read(png))
                        overlay.writestr(png, tile)
                if not path.endswith('.json'):
                    continue
                raw = jar.read(path)
                if raw.startswith(b'\xef\xbb\xbf'):
                    overlay.writestr(path, raw[3:])
                if not path.startswith('assets/travelersbackpack/models/block/'):
                    continue
                model = json.loads(raw)
                if model.get('fabric:type') != 'travelersbackpack:backpack':
                    continue
                parts = ['backpack_base', 'backpack_tanks', 'backpack_sleeping_bag']
                nose = f'backpack_{Path(path).stem}_nose'
                if f'assets/travelersbackpack/models/block/{nose}.json' in jar.namelist():
                    parts.append(nose)
                elements = [e for part in parts for e in read_model(jar, part)['elements']]
                textures = {'0': model['backpackTexture'], 'bag': 'travelersbackpack:block/bag/red_sleeping_bag'}
                assert elements and f"assets/travelersbackpack/textures/{model['backpackTexture'].split(':')[-1]}.png" in jar.namelist(), path
                overlay.writestr(path, json.dumps({'textures': textures, 'elements': elements}))

    # Default Universal Graves uses a dynamic head display, not a block model.
    with ZipFile(client) as vanilla:
        for locked, skin in [('false', 'skeleton/skeleton'), ('true', 'player/wide/steve')]:
            source = vanilla.read(f'assets/minecraft/textures/entity/{skin}.png')
            faces = {}
            for name, x, y in [('down',16,0), ('up',8,0), ('west',0,8), ('north',8,8), ('east',16,8), ('south',24,8)]:
                texture = f'grave_{locked}_{name}'
                tile = check_output(['convert','png:-','-crop',f'8x8+{x}+{y}','+repage','png:-'],input=source)
                overlay.writestr(f'assets/universal_graves/textures/block/{texture}.png', tile)
                faces[name] = {'texture': f'universal_graves:block/{texture}', 'uv': [0,0,16,16]}
            for rotation in range(16):
                element = {'from':[4,0,4], 'to':[12,8,12], 'faces':faces,
                           'rotation':{'axis':'y','angle':-22.5*rotation,'origin':[8,4,8]}}
                overlay.writestr(f'assets/universal_graves/models/block/head_{locked}_{rotation}.json', json.dumps({'elements':[element]}))
        variants = {f'is_locked={locked},rotation={r}': {'model':f'universal_graves:block/head_{locked}_{r}'}
                    for locked in ['false','true'] for r in range(16)}
        for block in ('grave','container_grave','visual_grave'):
            overlay.writestr(f'assets/universal_graves/blockstates/{block}.json', json.dumps({'variants': variants}))

    # The multipart file omits the pipe's dynamically rendered connection arms.
    directions = ['down','up','north','south','west','east']
    multipart = [{'apply':{'model':'create:block/fluid_pipe/core_'+axis}} for axis in 'xyz']
    for i, name in enumerate(directions):
        start, end = [4]*3, [12]*3
        axis = [1,2,0][i//2]
        start[axis], end[axis] = (12,16) if i%2 else (0,4)
        faces = {side:{'texture':'create:block/pipes','uv':[4,0,8,8]} for side in directions if side != directions[i^1]}
        model = f'fluid_pipe/arm_{name}'
        overlay.writestr(f'assets/create/models/block/{model}.json', json.dumps({'elements':[{'from':start,'to':end,'faces':faces}]}))
        multipart.append({'when':{name:'true'}, 'apply':{'model':f'create:block/{model}'}})
    overlay.writestr('assets/create/blockstates/fluid_pipe.json', json.dumps({'multipart':multipart}))
