"""
DRL EMS Dashboard - Flask Backend
Run: python app.py  (from the dashboard/ folder)
Training is executed inside the Docker container hev_trainer_blr via docker exec.
"""
import os
import sys
import json
import uuid
import queue
import threading
import subprocess
from datetime import datetime
from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
SESSIONS_FILE = os.path.join(BASE_DIR, 'sessions.json')
UPLOADS_DIR   = os.path.join(BASE_DIR, 'uploads')
RUNNERS_DIR   = os.path.join(BASE_DIR, 'runners')
PARENT_DIR    = os.path.normpath(os.path.join(BASE_DIR, '..'))

# ── Docker configuration ───────────────────────────────────────────────────
DOCKER_CONTAINER  = 'hev_trainer_blr'
CONTAINER_WORKDIR = '/workspace'   # host PARENT_DIR is mounted here

def _to_container_path(host_path: str) -> str:
    """Convert an absolute host Windows path to the equivalent container path."""
    rel = os.path.relpath(host_path, PARENT_DIR)
    return CONTAINER_WORKDIR + '/' + rel.replace('\\', '/')

def _ensure_container_running() -> tuple[bool, str]:
    """Start the container if it is not already running. Returns (ok, error)."""
    result = subprocess.run(
        ['docker', 'inspect', '-f', '{{.State.Status}}', DOCKER_CONTAINER],
        capture_output=True, text=True,
    )
    status = result.stdout.strip()
    if status == 'running':
        return True, ''
    start = subprocess.run(
        ['docker', 'start', DOCKER_CONTAINER],
        capture_output=True, text=True,
    )
    if start.returncode != 0:
        return False, start.stderr.strip()
    return True, ''

def _build_docker_cmd(runner_container_path: str, extra_args: list[str]) -> list[str]:
    return ['docker', 'exec', '-i', DOCKER_CONTAINER,
            'python', '-u', runner_container_path] + extra_args

os.makedirs(UPLOADS_DIR, exist_ok=True)

# ── SSE broadcast state ────────────────────────────────────────────────────
_subscribers: list[queue.Queue] = []
_sub_lock   = threading.Lock()

def _broadcast(msg: dict) -> None:
    with _sub_lock:
        dead = []
        for q in _subscribers:
            try:
                q.put_nowait(msg)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _subscribers.remove(q)

def _subscribe() -> queue.Queue:
    q: queue.Queue = queue.Queue(maxsize=1000)
    with _sub_lock:
        _subscribers.append(q)
    return q

def _unsubscribe(q: queue.Queue) -> None:
    with _sub_lock:
        if q in _subscribers:
            _subscribers.remove(q)

# ── Active training process ────────────────────────────────────────────────
_active_proc: subprocess.Popen | None = None
_active_session_id: str | None = None
_proc_lock = threading.Lock()

# ── Session persistence ────────────────────────────────────────────────────
def _load_sessions() -> dict:
    if os.path.exists(SESSIONS_FILE):
        with open(SESSIONS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {'sessions': []}

def _save_sessions(data: dict) -> None:
    with open(SESSIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

# ── Routes ─────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/sessions')
def get_sessions():
    return jsonify(_load_sessions())

@app.route('/api/sessions/<session_id>', methods=['DELETE'])
def delete_session(session_id):
    data = _load_sessions()
    data['sessions'] = [s for s in data['sessions'] if s['id'] != session_id]
    _save_sessions(data)
    return jsonify({'ok': True})

@app.route('/api/sessions/<session_id>')
def get_session(session_id):
    data = _load_sessions()
    session = next((s for s in data['sessions'] if s['id'] == session_id), None)
    if not session:
        return jsonify({'error': 'Not found'}), 404
    return jsonify(session)

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    f = request.files['file']
    if not f.filename:
        return jsonify({'error': 'Empty filename'}), 400
    safe_name = str(uuid.uuid4())[:8] + '_' + os.path.basename(f.filename)
    path = os.path.join(UPLOADS_DIR, safe_name)
    f.save(path)
    return jsonify({'filename': safe_name, 'original': f.filename})

@app.route('/api/training/start', methods=['POST'])
def start_training():
    global _active_proc, _active_session_id

    with _proc_lock:
        if _active_proc and _active_proc.poll() is None:
            return jsonify({'error': 'Training already running'}), 409

    body         = request.json or {}
    algorithm    = body.get('algorithm', 'DDPG')
    data_file    = body.get('data_file', '')
    max_episodes = int(body.get('max_episodes', 100))
    session_name = body.get('name') or f"{algorithm} – {datetime.now().strftime('%d %b %Y %H:%M')}"

    data_path = os.path.join(UPLOADS_DIR, data_file)
    if not os.path.exists(data_path):
        return jsonify({'error': 'Data file not found. Upload a driving cycle CSV first.'}), 400

    session_id = str(uuid.uuid4())
    session = {
        'id':                session_id,
        'name':              session_name,
        'algorithm':         algorithm,
        'date':              datetime.now().isoformat(),
        'status':            'running',
        'episodes_completed': 0,
        'max_episodes':      max_episodes,
        'best_fuel_100km':   None,
        'final_soc':         None,
        'metrics': {
            'fuel_100km':   [],
            'soc_final':    [],
            'mean_reward':  [],
            'exploration':  [],
        }
    }
    db = _load_sessions()
    db['sessions'].insert(0, session)
    _save_sessions(db)

    ok, err = _ensure_container_running()
    if not ok:
        _finalize(session_id, False)
        return jsonify({'error': f'Could not start Docker container: {err}'}), 500

    runner_name   = 'ddpg_runner.py' if algorithm == 'DDPG' else 'dqn_runner.py'
    runner_cpath  = _to_container_path(os.path.join(RUNNERS_DIR, runner_name))
    data_cpath    = _to_container_path(data_path)

    cmd = _build_docker_cmd(runner_cpath, [
        '--data',     data_cpath,
        '--episodes', str(max_episodes),
        '--parent',   CONTAINER_WORKDIR,
    ])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    with _proc_lock:
        _active_proc = proc
        _active_session_id = session_id

    log_path = os.path.join(BASE_DIR, 'runner.log')
    log_fp   = open(log_path, 'a', encoding='utf-8', buffering=1)
    log_fp.write(f'\n=== {datetime.now().isoformat()}  session={session_id} ===\n')
    log_fp.write(f'cmd: {" ".join(cmd)}\n')

    def _reader():
        global _active_proc, _active_session_id
        try:
            for raw in proc.stdout:
                raw = raw.rstrip()
                if not raw:
                    continue
                if raw.startswith('{'):
                    try:
                        msg = json.loads(raw)
                        _broadcast(msg)
                        if msg.get('type') == 'episode':
                            _persist_metric(session_id, msg)
                            log_fp.write(f'ep {msg.get("episode")}: fuel={msg.get("fuel_100km")} soc={msg.get("soc_final")}\n')
                    except json.JSONDecodeError as e:
                        log_fp.write(f'bad JSON: {raw[:200]}  ({e})\n')
                    except Exception as e:
                        log_fp.write(f'handler err: {e}\n')
                else:
                    log_fp.write(f'{raw}\n')
        finally:
            proc.wait()
            log_fp.write(f'exited rc={proc.returncode}\n')
            log_fp.close()
            _finalize(session_id, proc.returncode == 0)
            with _proc_lock:
                _active_proc = None
                _active_session_id = None
            _broadcast({'type': 'done', 'session_id': session_id})

    threading.Thread(target=_reader, daemon=True).start()
    return jsonify({'session_id': session_id})


def _persist_metric(session_id: str, msg: dict) -> None:
    db = _load_sessions()
    for s in db['sessions']:
        if s['id'] != session_id:
            continue
        m = s['metrics']
        for key in ('fuel_100km', 'soc_final', 'mean_reward', 'exploration'):
            if key in msg:
                m[key].append(round(float(msg[key]), 5))
        s['episodes_completed'] = msg.get('episode', 0) + 1
        if m['fuel_100km']:
            s['best_fuel_100km'] = round(min(m['fuel_100km']), 4)
        if m['soc_final']:
            s['final_soc'] = round(m['soc_final'][-1], 4)
        break
    _save_sessions(db)


def _finalize(session_id: str, success: bool) -> None:
    db = _load_sessions()
    for s in db['sessions']:
        if s['id'] == session_id:
            s['status'] = 'completed' if success else 'stopped'
            break
    _save_sessions(db)


@app.route('/api/training/stop', methods=['POST'])
def stop_training():
    with _proc_lock:
        if not (_active_proc and _active_proc.poll() is None):
            return jsonify({'ok': False, 'message': 'No training is running'})

    # Killing the host-side docker CLI does NOT stop the python process inside
    # the container — that keeps running on the GPU.  Kill the runner inside
    # the container first, then terminate the host-side process.
    kill = subprocess.run(
        ['docker', 'exec', DOCKER_CONTAINER,
         'pkill', '-9', '-f', 'runners/(ddpg|dqn|test)_runner\\.py'],
        capture_output=True, text=True,
    )
    with _proc_lock:
        if _active_proc and _active_proc.poll() is None:
            _active_proc.terminate()
    return jsonify({'ok': True, 'pkill_rc': kill.returncode})


@app.route('/api/training/status')
def training_status():
    with _proc_lock:
        running = bool(_active_proc and _active_proc.poll() is None)
        return jsonify({'running': running, 'session_id': _active_session_id})


@app.route('/api/training/stream')
def training_stream():
    q = _subscribe()

    def generate():
        try:
            while True:
                try:
                    msg = q.get(timeout=20)
                    yield f"data: {json.dumps(msg)}\n\n"
                    if msg.get('type') == 'done':
                        break
                except queue.Empty:
                    yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
        finally:
            _unsubscribe(q)

    return Response(
        generate(),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.route('/api/testing/run', methods=['POST'])
def run_test():
    body       = request.json or {}
    algorithm  = body.get('algorithm', 'DDPG')
    data_file  = body.get('data_file', '')
    checkpoint = body.get('checkpoint', '')

    data_path = os.path.join(UPLOADS_DIR, data_file)
    if not os.path.exists(data_path):
        return jsonify({'error': 'Data file not found. Upload a driving cycle CSV first.'}), 400

    ok, err = _ensure_container_running()
    if not ok:
        return jsonify({'error': f'Could not start Docker container: {err}'}), 500

    runner_cpath = _to_container_path(os.path.join(RUNNERS_DIR, 'test_runner.py'))
    data_cpath   = _to_container_path(data_path)

    extra = ['--algorithm', algorithm, '--data', data_cpath, '--parent', CONTAINER_WORKDIR]
    if checkpoint:
        extra.extend(['--checkpoint', checkpoint])

    cmd = _build_docker_cmd(runner_cpath, extra)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        lines = [l.strip() for l in result.stdout.splitlines() if l.strip().startswith('{')]
        if not lines:
            err = (result.stderr or result.stdout or 'No output produced')[:500]
            return jsonify({'error': err}), 500
        return jsonify(json.loads(lines[-1]))
    except subprocess.TimeoutExpired:
        return jsonify({'error': 'Test run timed out (10 min limit)'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/checkpoints')
def list_checkpoints():
    algorithm = request.args.get('algorithm', 'DDPG')
    folder    = 'Camry' if algorithm == 'DDPG' else 'DQN'
    ckpt_dir  = os.path.join(PARENT_DIR, 'Checkpoints', folder)
    manifest  = os.path.join(ckpt_dir, 'checkpoint')
    if not os.path.exists(manifest):
        return jsonify({'checkpoints': []})
    checkpoints = []
    with open(manifest) as f:
        for line in f:
            if 'model_checkpoint_path' in line and '"' in line:
                checkpoints.append(line.split('"')[1])
    return jsonify({'checkpoints': list(reversed(checkpoints))})


if __name__ == '__main__':
    print('=' * 60)
    print('  DRL BASED EMS OPTIMISER BENGALURU  –  Dashboard')
    print('  http://localhost:5050')
    print('=' * 60)
    app.run(host='0.0.0.0', port=5050, debug=False, threaded=True)
