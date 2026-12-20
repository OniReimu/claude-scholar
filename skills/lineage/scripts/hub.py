"""Arbor (lineage hub): one page for the clusters and every registered project.

    python3 hub.py [--config ~/.claude/lineage-hub/hub.json] [--out ~/.claude/lineage-hub]

One read-only ssh call per cluster per run: date and qstat, plus pbsnodes for a cluster whose GPU
floor plan is drawn (kind "nodes"); a kind "jobs" cluster shows only my own jobs. Each project's
already-collected docs/lineage.json supplies its map; ~/.claude/lineage-hub/names.json, if present
({project id: {node name: short name}}), gives lines short names. Writes <out>/cluster-<name>.json
(each cluster's last good probe) and <out>/index.html. A failed probe reuses that cluster's last
good snapshot and shows its error; the other clusters are unaffected.
"""
import argparse, json, os, re, shlex, subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
HUB = Path.home() / '.claude' / 'lineage-hub'
SEP = '@@LINEAGE-HUB@@'


def hms(s):
    p = (s or '0:0').split(':')
    return int(p[0]) * 60 + int(p[1])


def jobnum(jid):
    m = re.match(r'\d+', jid)
    return int(m.group()) if m else 0


def gpu_hosts(j):
    """{node: ngpus} from exec_vnode chunks; falls back to exec_host + Resource_List.ngpus."""
    out = {}
    for chunk in re.findall(r'\(([^)]*)\)', j.get('exec_vnode', '')):
        for part in chunk.split('+'):
            g = re.search(r'ngpus=(\d+)', part)
            if g:
                host = part.split(':')[0].split('[')[0]
                out[host] = out.get(host, 0) + int(g.group(1))
    ngpus = int(j.get('Resource_List', {}).get('ngpus') or 0)
    if not out and ngpus and j.get('exec_host'):
        out[j['exec_host'].split('/')[0]] = ngpus
    return out


def probe_host(c):
    """One ssh call to a plain GPU server (no scheduler): each card's real load and whose processes hold it."""
    q = 'nvidia-smi --format=csv,noheader,nounits --query-'
    cmd = ('date -Iseconds && echo %s && %sgpu=uuid,name,utilization.gpu,memory.used,memory.total && echo %s && '
           '%scompute-apps=gpu_uuid,pid,used_memory && echo %s && ps -eo pid=,user:32=,etimes=' % (SEP, q, SEP, q, SEP))
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', c['ssh'], cmd],
                       capture_output=True, text=True, timeout=60)
    parts = r.stdout.split(SEP)
    if r.returncode or len(parts) != 4:
        raise RuntimeError('ssh exit %d: %s' % (r.returncode, (r.stderr.strip().splitlines() or ['no output'])[-1]))
    when = parts[0].strip()
    datetime.fromisoformat(when)
    ps = {x[0]: (x[1], int(x[2])) for x in (l.split() for l in parts[3].splitlines()) if len(x) == 3}
    gpus = {}
    for l in parts[1].strip().splitlines():
        u, name, util, used, total = [x.strip() for x in l.split(',')]
        gpus[u] = {'model': name.replace('NVIDIA ', ''), 'util': int(util), 'mem_used': int(used), 'mem_total': int(total), 'procs': []}
    for l in parts[2].strip().splitlines():
        u, pid, mem = [x.strip() for x in l.split(',')]
        user, secs = ps.get(pid, ('未知用户', 0))
        gpus[u]['procs'].append({'user': user, 'elapsed_min': secs // 60, 'mem': int(mem)})
    return {'name': c['name'], 'collected_at': when, 'queued': 0, 'my_queued': 0, 'mine': [], 'gpus': list(gpus.values())}


def probe(c):
    """One ssh call: date and jobs (with history) as JSON; a "nodes" cluster adds its queue's nodes."""
    floor = c.get('kind', 'nodes') == 'nodes'
    # a floor-plan cluster lists its whole queue (other users fill the tiles); a jobs cluster only my jobs
    cmd = 'date -Iseconds && echo %s && qstat -x -f -F json %s' % (
        SEP, shlex.quote(c['queue']) if floor else '-u ' + shlex.quote(c['user']))
    if floor:
        cmd += ' && echo %s && pbsnodes -a -F json' % SEP
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'Compression=yes',
                        c['ssh'], cmd], capture_output=True, text=True, timeout=60)
    parts = r.stdout.split(SEP)
    if r.returncode or len(parts) != 2 + floor:
        raise RuntimeError('ssh exit %d: %s' % (r.returncode, (r.stderr.strip().splitlines() or ['no output'])[-1]))
    when = parts[0].strip()
    datetime.fromisoformat(when)
    jobs = json.loads(parts[1], strict=False).get('Jobs', {})
    pnodes = json.loads(parts[2], strict=False)['nodes'] if floor else {}

    nodes, assigned = {}, {}
    for name, n in pnodes.items():
        ra = n.get('resources_available', {})
        if c['queue'] in str(ra.get('Qlist', '')).split(',') and int(ra.get('ngpus') or 0) > 0 \
                and not re.search(r'down|offline|unknown', n.get('state', '')):
            nodes[name] = int(ra['ngpus'])
            assigned[name] = int(n.get('resources_assigned', {}).get('ngpus') or 0)
    snap = {'name': c['name'], 'collected_at': when, 'queued': 0, 'my_queued': 0,
            'nodes': nodes, 'assigned': assigned, 'running': [], 'mine': []}
    for jid, j in jobs.items():
        user, s = j.get('Job_Owner', '').split('@')[0], j.get('job_state')
        if s in ('Q', 'H'):
            snap['queued'] += 1
            snap['my_queued'] += user == c['user']
        rec = {'id': jid, 'name': j.get('Job_Name', ''), 'user': user, 'state': s,
               'elapsed_min': hms(j.get('resources_used', {}).get('walltime')),
               'limit_min': hms(j.get('Resource_List', {}).get('walltime'))}
        if user == c['user']:  # the top folder of the output path under my area names the job's project
            m = re.search(r'/%s/(?:Data/projects/|(?!Data/projects/))([^/]+)/' % re.escape(user), j.get('Output_Path', '').split(':', 1)[-1])
            if m:
                rec['dir'] = m.group(1)
        if 'Exit_status' in j:
            rec['exit'] = j['Exit_status']
        try:  # submission time orders jobs across clusters
            rec['at'] = datetime.strptime(j.get('qtime', ''), '%a %b %d %H:%M:%S %Y').timestamp()
        except ValueError:
            rec['at'] = 0
        if s == 'R':
            rec['gpus'] = gpu_hosts(j)
            if rec['gpus']:
                snap['running'].append(rec)
        if user == c['user']:
            snap['mine'].append(rec)
    # unfinished jobs always kept, then the newest finished ones, 30 in all, newest first
    live = [j for j in snap['mine'] if j['state'] != 'F']
    mine = live + sorted((j for j in snap['mine'] if j['state'] == 'F'), key=lambda j: -jobnum(j['id']))[:30]
    snap['mine'] = sorted(mine, key=lambda j: -jobnum(j['id']))
    return snap


def job_prefixes(n):
    """The node's job-name prefixes: matched_prefixes plus literal patterns (not paths or globs)."""
    pats = [p for p in n.get('patterns', []) if re.fullmatch(r'[A-Za-z0-9_.-]+', p)]
    return set(n.get('matched_prefixes') or []) | set(pats)


def attribute(j, projects):
    """Owner project and line of one of my jobs. The project is the job's output directory: the top-level
    folder under my own area (`dir`), looked up in each project's `dirs`. A folder no project lists is shown
    under its own name. Only a job without such a folder (output straight into my area, or an old snapshot)
    falls back to the project's job-name pattern. Lines within a project still come from job-name prefixes."""
    name, d = j['name'], j.get('dir')
    if d:
        hit = [p for p in projects if d in p['_dirs']]
        if not hit:
            return {'project': None, 'group': d, 'line': '', 'version': name}
    else:
        hit = [p for p in projects if re.search(p['_jobs'], name)]
    for p in hit:
        best = None
        for n in p['_nodes']:
            for pre in job_prefixes(n):
                # v77 matches v77app, v2 must not match v22
                if name.startswith(pre) and not name[len(pre):len(pre) + 1].isdigit() \
                        and (best is None or len(pre) > len(best[1])):
                    best = (n, pre)
        if best:
            return {'project': p['id'], 'project_title': p['title'], 'line': best[0].get('short') or best[0]['name'], 'line_en': best[0].get('en') or best[0]['name'],
                    'version': best[1], 'node': best[0]['id']}
        return {'project': p['id'], 'project_title': p['title'], 'line': '', 'version': name}
    return {'project': None, 'line': '', 'version': name}


def recollect(p, max_age_min=60):
    """Rerun the project's own collector when its map is older than an hour; a failure keeps the old map."""
    root = Path(p['path']).expanduser()
    f = root / 'docs' / 'lineage.json'
    if not (root / 'docs' / 'lineage.md').exists() or (f.exists() and time.time() - f.stat().st_mtime < max_age_min * 60):
        return False
    if f.exists():
        os.utime(f)  # a collector that keeps failing is retried hourly, not every run
    try:
        subprocess.run([sys.executable, str(HERE / 'lineage.py'), 'collect'], cwd=root, capture_output=True, timeout=150)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return True


def load_project(p, short, en):
    """Page entry for one registered project; `_nodes` (raw lineage nodes) and `_jobs` are for attribution.
    `short` maps exact node names to short display names."""
    out = {k: p[k] for k in ('id', 'title', 'subtitle')}
    out['_nodes'], out['_jobs'], out['_dirs'] = [], p['jobs'], p.get('dirs') or []
    f = Path(p['path']).expanduser() / 'docs' / 'lineage.json'
    if not f.exists():
        return out
    d = json.loads(f.read_text())
    for n in d['nodes']:
        if n.get('name') in short:
            n['short'] = short[n['name']]
        if n.get('name') in en:
            n['en'] = en[n['name']]
    keep = ['id', 'name', 'short', 'en', 'parent', 'lifecycle', 'group', 'blocks', 'jobs', 'artifacts', 'last_activity',
            'intent', 'verdict', 'claim', 'patterns', 'line']
    N = []
    for n in d['nodes']:
        m = {k: n.get(k) for k in keep if n.get(k) not in (None, '', [], 0)}
        m['versions'] = n.get('matched_prefixes') or [x for x in n.get('patterns', []) if re.fullmatch(r'v\d+[a-z0-9]*', x)]
        N.append(m)
    att = [{'level': 'bad', 'kind': '挡着投稿', 'kind_en': 'Blocks submission', 'title': n.get('short') or n['name'],
            'title_en': n.get('en') or n['name'], 'detail': n['blocks'], 'detail_en': n['blocks'], 'node': n['id']}
           for n in d['nodes'] if n.get('blocks') and n.get('lifecycle') == 'open']
    # the collector lists all my cluster jobs; keep this project's (names may end in a truncation '*')
    de = [x for x in d.get('died_early') or [] if re.search(p['jobs'], x['name'].rstrip('*'))]
    if de:
        lo, hi = min(x['elapsed_min'] for x in de), max(x['elapsed_min'] for x in de)
        alo, ahi = min(x['asked_min'] for x in de) // 60, max(x['asked_min'] for x in de) // 60
        att.append({'level': 'warn', 'kind': '刚启动就结束', 'kind_en': 'Died early', 'key': ' '.join(sorted(str(x.get('id', x['name'])) for x in de)),
                    'title': f"{len(de)} 个任务几分钟内就结束了", 'title_en': f"{len(de)} jobs ended within minutes",
                    'detail': f"运行了 {lo} 到 {hi} 分钟，申请的是 {alo} 到 {ahi} 小时",
                    'detail_en': f"ran {lo} to {hi} min against a {alo} to {ahi} h request"})
    un = d.get('unsynced') or []
    if un:
        att.append({'level': 'warn', 'kind': '结果没取回', 'kind_en': 'Not retrieved',
                    'title': f"{len(un)} 组结果还留在集群上，本地没有", 'title_en': f"{len(un)} result sets are still on the cluster only",
                    'detail': '、'.join(f"{x['prefix']}（{x['remote']} 个文件）" for x in un),
                    'detail_en': ', '.join(f"{x['prefix']} ({x['remote']} file{'' if x['remote'] == 1 else 's'})" for x in un)})
    out.update(collected_at=d['collected_at'], source=d['source'], nodes=N, attention=att, _nodes=d['nodes'])
    return out


def floor_plan(snap, user, projects):
    """GPU tiles per node, each mine (attributed to a project line), other, or idle."""
    tiles = {n: [] for n in snap['nodes']}
    for j in snap['running']:
        job = {'user': j['user'], 'name': j['name'], 'elapsed_min': j['elapsed_min'], 'limit_min': j['limit_min']}
        mine = j['user'] == user
        if mine:
            job.update(attribute(j, projects))
        for host, g in j['gpus'].items():
            if host in tiles:
                tiles[host] += [{'state': 'mine' if mine else 'other', 'job': job}] * g
    # the nodes' own count of assigned GPUs is the authority on what is idle; cover any job we could not place
    for n, a in snap.get('assigned', {}).items():
        if n in tiles and a > len(tiles[n]):
            tiles[n] += [{'state': 'other', 'job': {'user': '未知用户', 'name': '', 'elapsed_min': 0, 'limit_min': 1}}] * (a - len(tiles[n]))
    return [{'name': n, 'gpus': g + [{'state': 'idle'}] * (snap['nodes'][n] - len(g))} for n, g in sorted(tiles.items())]


def snapshot(c, out):
    """(snapshot, error): a fresh probe, saved as this cluster's last good one; on failure that last good one."""
    f = out / ('cluster-%s.json' % c['name'].lower())
    try:
        snap = probe_host(c) if c.get('kind') == 'host' else probe(c)
        f.write_text(json.dumps(snap, ensure_ascii=False, indent=1))
        return snap, None
    except Exception as e:  # any failure keeps the last good snapshot
        err = ((str(e).strip().splitlines() or [''])[0] or type(e).__name__)[:200]
    try:
        return json.loads(f.read_text()), err
    except (OSError, ValueError):
        return {'name': c['name'], 'collected_at': None, 'queued': 0, 'my_queued': 0,
                'nodes': {}, 'running': [], 'mine': []}, err


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', default=str(HUB / 'hub.json'))
    ap.add_argument('--out', default=str(HUB))
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).expanduser().read_text())
    clusters = cfg.get('clusters') or [dict(cfg['cluster'], kind='nodes')]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    names_f = HUB / 'names.json'
    names = json.loads(names_f.read_text()) if names_f.exists() else {}
    for p in cfg['projects']:  # at most one refresh per run, so the 5-minute build never waits on two
        if recollect(p):
            break
    projects = [load_project(p, names.get(p['id'], {}), names.get(p['id'] + '_en', {})) for p in cfg['projects']]

    views, jobs, said = [], [], []
    for c in clusters:
        snap, err = snapshot(c, out)
        v = {'name': c['name'], 'name_en': c.get('name_en', c['name']), 'kind': c.get('kind', 'nodes'), 'user': c['user'], **{k: snap[k] for k in ('collected_at', 'queued', 'my_queued')}}
        mine = [dict(attribute(j, projects), cluster=c['name'], name=j['name'], state=j['state'],
                     elapsed_min=j['elapsed_min'], limit_min=j['limit_min'], at=j.get('at', 0), **({'exit': j['exit']} if 'exit' in j else {}))
                for j in snap['mine']]
        if v['kind'] == 'nodes':
            v['nodes'] = floor_plan(snap, c['user'], projects)
            g = [t['state'] for n in v['nodes'] for t in n['gpus']]
            said.append('%s %d GPUs (%d idle, %d mine, %d other), queued %d' % (
                c['name'], len(g), g.count('idle'), g.count('mine'), g.count('other'), v['queued']))
        elif v['kind'] == 'host':
            v['gpus'] = [dict(g, state='idle' if not g['procs'] else 'mine' if any(x['user'] == c['user'] for x in g['procs'])
                              else 'other') for g in snap.get('gpus', [])]
            said.append('%s %d GPUs (%d idle)' % (c['name'], len(v['gpus']), sum(g['state'] == 'idle' for g in v['gpus'])))
        else:
            said.append('%s %d mine (%d live)' % (c['name'], len(mine), sum(j['state'] != 'F' for j in mine)))
        if err:
            v['error'] = err
            said[-1] += ' ERROR ' + err
        views.append(v)
        jobs += mine
    jobs.sort(key=lambda j: -j['at'])  # newest first across clusters
    for p in projects:
        # a running or queued job of a mapped project that no line claims must not go unnoticed
        loose = sorted({j['name'] for j in jobs if j['project'] == p['id'] and not j.get('node') and j['state'] != 'F'})
        if loose and p.get('nodes'):
            p['attention'].append({'level': 'warn', 'kind': '没归到线', 'kind_en': 'Unmapped',
                                   'title': f"{len(loose)} 个在跑或排队的任务没归到任何一条线",
                                   'title_en': f"{len(loose)} running or queued jobs match no line",
                                   'detail': '、'.join(loose), 'detail_en': ', '.join(loose)})
        p.pop('_nodes'), p.pop('_jobs'), p.pop('_dirs')
        p.setdefault('collected_at', views[0]['collected_at'])

    data = json.dumps({'clusters': views, 'jobs': jobs, 'projects': projects}, ensure_ascii=False).replace('</', '<\\/')
    # the template is a page body (it is also published as an artifact); a local file needs its own head
    head = '<!doctype html><html lang="zh" data-theme="light"><script>try{document.documentElement.dataset.theme=localStorage.getItem("arbor-theme")||"light"}catch(e){}</script><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    head += '<link rel="icon" href="data:image/svg+xml,%3Csvg%20viewBox%3D%220%200%2024%2024%22%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%3E%3Crect%20width%3D%2224%22%20height%3D%2224%22%20rx%3D%226%22%20fill%3D%22%233f51e0%22/%3E%3Cpath%20d%3D%22M12%2019V11M12%2014L7.5%209.5M12%2011l4.5-4.5%22%20stroke%3D%22%23fff%22%20stroke-width%3D%221.8%22%20stroke-linecap%3D%22round%22%20fill%3D%22none%22/%3E%3Ccircle%20cx%3D%227.5%22%20cy%3D%229%22%20r%3D%221.9%22%20fill%3D%22%23fff%22/%3E%3Ccircle%20cx%3D%2216.5%22%20cy%3D%226.5%22%20r%3D%221.9%22%20fill%3D%22%23fff%22/%3E%3Ccircle%20cx%3D%2212%22%20cy%3D%2219%22%20r%3D%221.6%22%20fill%3D%22%23fff%22/%3E%3C/svg%3E">'
    html = head + (HERE / 'hub_template.html').read_text().replace('/*DATA*/', data)
    tmp = out / 'index.html.tmp'
    tmp.write_text(html)
    tmp.replace(out / 'index.html')
    print('hub: %s; %d jobs, %d projects -> %s' % ('; '.join(said), len(jobs), len(projects), out / 'index.html'))


if __name__ == '__main__':
    main()
