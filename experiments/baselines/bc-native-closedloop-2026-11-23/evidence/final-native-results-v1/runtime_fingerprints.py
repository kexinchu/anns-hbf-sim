"""Fail-closed fingerprints for the frozen native ANNS comparison.

Collection only enumerates local files. Hashing is explicit, streamed, and may
share a cache across cases (one read per unchanged resolved file). No subprocess,
benchmark, network call, or device access is performed on import. The caller must
hold the common measurement lock while hashing/validating and running a case.
System loader/Python/OS files are outside this experiment-asset manifest.
"""
import hashlib
import json
import os
from pathlib import Path


def _absolute(path):
    # Keep the lexical symlink path; resolve identity separately.
    return Path(os.path.abspath(os.fspath(path)))


def _options(args):
    out = {}
    for i, arg in enumerate(args):
        if not str(arg).startswith('--'):
            continue
        name, sep, value = str(arg).partition('=')
        if name in out:
            raise ValueError('Repeated adapter option: ' + name)
        out[name] = value if sep else (str(args[i + 1]) if i + 1 < len(args) and not str(args[i + 1]).startswith('--') else True)
    return out


def _inventory(directory, pattern):
    directory = _absolute(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    paths = []
    for p in sorted(directory.glob(pattern)):
        if p.is_dir():
            raise ValueError('Unexpected subdirectory in asset inventory: ' + str(p))
        if not p.is_file():
            raise FileNotFoundError('Missing/dangling/nonregular asset: ' + str(p))
        paths.append(str(p))
    if not paths:
        raise ValueError('Empty required asset inventory: ' + str(directory / pattern))
    return {'directory': str(directory), 'directory_realpath': str(directory.resolve(strict=True)), 'pattern': pattern, 'paths': paths}


def collect_assets(root, case, split):
    """Resolve exactly supported adapter conventions without running adapters.

    Index prefix inventories conservatively include all matching files; page
    search freezes its complete index directory (including unused nav variants).
    case_binding separately records the actually selected index/nav/cache/CLI.
    Both timing and diagnostic binaries are frozen for split follow-ups.
    """
    if split not in ('tune', 'test', 'profile'):
        raise ValueError(split)
    root = _absolute(root)
    opts = _options(case['args'])
    for name in ('--root', '--output', '--split', '--budget-mib', '--cpus'):
        if name in opts:
            raise ValueError('Runner-controlled option in case args: ' + name)
    adapter = root / case['adapter']
    adapter_name = Path(case['adapter']).name
    kind = opts.get('--kind', 'timing')
    if kind not in ('timing', 'instrumented'):
        raise ValueError(kind)
    files, inventories = {}, []

    def add(path, role, small=False):
        path = _absolute(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        item = files.setdefault(str(path), {'path': str(path), 'roles': [], 'recheck_sha256': False})
        if role not in item['roles']:
            item['roles'].append(role)
        item['recheck_sha256'] |= small

    def inventory(directory, pattern, role, small=False):
        item = _inventory(directory, pattern)
        inventories.append(item)
        for path in item['paths']:
            add(path, role, small)

    add(adapter, 'adapter', True)
    add(root / 'monitor_native.py', 'monitor', True)
    add(Path(__file__), 'fingerprint_helper', True)
    add(root / 'data' / (split + '.fbin'), 'query')
    add(root / 'data' / (split + '.truth'), 'truth')
    if '--cold' not in opts:
        add(root / 'data/cachetrain.fbin', 'warmup')
    binding = {'family': case['family'], 'adapter': str(adapter), 'args': list(case['args']), 'split': split, 'actual_k': 10, 'kind': kind}

    if case['adapter'].startswith('aisaq/'):
        suffixes = {'run_case.py': '', 'run_case_trained.py': '_trained', 'run_case_cacheplus.py': '_cacheplus', 'run_case_cacheplus_v2.py': '_cacheplus_v2', 'run_case_cacheplus_v3.py': '_cacheplus_v3'}
        if adapter_name not in suffixes:
            raise ValueError('Unsupported AiSAQ adapter: ' + adapter_name)
        suffix = suffixes[adapter_name]
        binaries = {k: root / 'aisaq/bin' / (stem + suffix) for k, stem in [('timing', 'search_control'), ('instrumented', 'search_metrics')]}
        if '--binary' in opts:
            binaries[kind] = _absolute(opts['--binary'])
        for k, path in binaries.items():
            add(path, 'binary_' + k, True)
        index = _absolute(opts['--index'])
        inventory(index.parent, index.name + '*', 'index')
        if opts.get('--cache-policy', 'bfs') in ('sample', 'hybrid'):
            add(root / 'data/cachetrain.fbin', 'cache_training')
        inventory(root / 'runtime/lib', '*', 'runtime_library')
        binding.update(index_prefix=str(index), binary=str(binaries[kind]), method=opts.get('--method', 'compact-resident'))
    elif case['adapter'].startswith('pagesearch/'):
        locations = {'run_case.py': ('bin', ''), 'run_case_cachefix.py': ('cachefix/bin', '-cachefix'), 'run_case_frozen_cache.py': ('cachefreeze/bin', '-cachefreeze'), 'run_case_frozen_distinct.py': ('distinct/bin', '-distinct'), 'run_case_pagecache.py': ('distinct/bin', '-distinct')}
        if adapter_name not in locations:
            raise ValueError('Unsupported page adapter: ' + adapter_name)
        method = opts.get('--method', 'octopus')
        if method not in ('starling', 'octopus'):
            raise ValueError(method)
        folder, suffix = locations[adapter_name]
        binary = root / 'pagesearch' / folder / (method + '-search' + suffix)
        add(binary, 'binary_timing_and_instrumented', True)
        index = _absolute(opts.get('--index', '/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes'))
        inventory(index, '*', 'page_index_directory')
        nav = int(opts.get('--nav-percent', 1))
        nav_prefix = index / ('sift1m_nav_index' if nav == 1 else f'sift1m_nav{nav}_index')
        if not list(index.glob(nav_prefix.name + '*')):
            raise FileNotFoundError(nav_prefix)
        node_artifact = opts.get('--cache-artifact')
        page_count = int(opts.get('--page-cache-pages', 0))
        page_artifact = opts.get('--page-cache-artifact') if page_count else None
        for artifact, leaf, role in [(node_artifact, 'cache_ids.bin', 'node_cache'), (page_artifact, 'page_offsets.bin', 'page_cache')]:
            if artifact:
                artifact = _absolute(artifact)
                add(artifact, role + '_metadata', True)
                add(artifact.parent / leaf, role + '_list', True)
                add(root / 'pagesearch/index-runtime.sha256', 'cache_index_lineage', True)
        if int(opts.get('--cache-nodes', 0)) > 0 and not node_artifact:
            training = root / ('data/cachetrain.fbin' if opts.get('--cache-train', 'common') == 'common' else 'pagesearch/training/sift1m_sample_data.bin')
            add(training, 'cache_training')
        inventory(root / 'runtime/lib', '*', 'runtime_library')
        binding.update(index_directory=str(index), binary=str(binary), method=method, nav_percent=nav, nav_prefix=str(nav_prefix), node_cache_count=int(opts.get('--cache-nodes', 0)), page_cache_pages=page_count, active_node_cache_artifact=node_artifact, active_page_cache_artifact=page_artifact)
    elif case['adapter'] in ('runtimes/pipeann/run_case.py', 'pipeann/run_case.py'):
        binaries = {k: root / 'runtimes/pipeann' / ('search_disk_index_' + k) for k in ('timing', 'instrumented')}
        for k, path in binaries.items():
            add(path, 'binary_' + k, True)
        index = _absolute(opts.get('--index', '/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/indices/sift1m_r64pq32'))
        inventory(index.parent, index.name + '*', 'index_including_nav_and_codec')
        library_dir = root / 'runtimes/pipeann/lib'
        if library_dir.is_dir():
            inventory(library_dir, '*', 'runtime_library')
        else:
            raise FileNotFoundError('Expected deployed Pipe runtime: ' + str(library_dir))
        binding.update(index_prefix=str(index), binary=str(binaries[kind]), codec=opts.get('--nbr-type', 'pq'))
    else:
        raise ValueError('Unsupported adapter: ' + str(adapter))
    return {'schema_version': 1, 'case_binding': binding, 'files': [files[k] for k in sorted(files)], 'inventories': inventories}


def _identity(path):
    p = Path(path)
    resolved = p.resolve(strict=True)
    s = p.stat()
    if not p.is_file():
        raise ValueError('Not a regular file: ' + str(p))
    return dict(realpath=str(resolved), size=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns, device=s.st_dev, inode=s.st_ino)


def _sha(path, identity, cache=None):
    key = identity['realpath']
    if cache is not None and key in cache:
        old_identity, digest = cache[key]
        if old_identity != identity:
            raise ValueError('Asset changed within fingerprint session: ' + str(path))
        return digest
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    if _identity(path) != identity:
        raise ValueError('Asset changed while hashing: ' + str(path))
    digest = h.hexdigest()
    if cache is not None:
        cache[key] = (identity, digest)
    return digest


def fingerprint_assets(assets, sha_cache=None):
    """Freeze enumerated assets; pass one shared dict for all frozen cases."""
    frozen = json.loads(json.dumps(assets))
    if sha_cache is None:
        sha_cache = {}
    for item in frozen['files']:
        identity = _identity(item['path'])
        item.update(identity)
        item['sha256'] = _sha(item['path'], identity, sha_cache)
    return frozen


def verify_fingerprints(frozen, full_sha=False, sha_cache=None):
    """Full SHA once per matrix; stat+small SHA immediately before each case.

    Per-case small hashes deliberately bypass startup cache. Large assets receive
    stat/realpath checks between full scans, not a claim of hostile-race safety.
    """
    if frozen.get('schema_version') != 1:
        raise ValueError('Unsupported fingerprint schema')
    for inventory in frozen['inventories']:
        if _inventory(inventory['directory'], inventory['pattern']) != inventory:
            raise ValueError('Asset inventory changed: ' + inventory['directory'])
    for item in frozen['files']:
        identity = _identity(item['path'])
        if any(item[k] != v for k, v in identity.items()):
            raise ValueError('Asset identity changed: ' + item['path'])
        if full_sha or item['recheck_sha256']:
            digest = _sha(item['path'], identity, sha_cache if full_sha else None)
            if digest != item['sha256']:
                raise ValueError('Asset content changed: ' + item['path'])
    return True


def verify_case(root, case, split, frozen, full_sha=False, sha_cache=None):
    """Also reject a frozen asset set attached to a different CLI or split."""
    current = collect_assets(root, case, split)
    for field in ('schema_version', 'case_binding', 'inventories'):
        if current[field] != frozen[field]:
            raise ValueError('Frozen case mismatch: ' + field)
    plain = [{k: item[k] for k in ('path', 'roles', 'recheck_sha256')} for item in frozen['files']]
    if current['files'] != plain:
        raise ValueError('Frozen asset path/role mismatch')
    return verify_fingerprints(frozen, full_sha=full_sha, sha_cache=sha_cache)
