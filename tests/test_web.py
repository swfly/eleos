"""Exercise console boundaries without calling a real model or editing a project."""

import asyncio
import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from unittest.mock import AsyncMock, patch

import pytest

from eleos.engine.setup import SetupProgress, SetupState
from eleos.engine.session import EngineConfig
from eleos.core.agent import Agent
from eleos.llm.client import CompletionResult
from eleos.messages import AgentState
from eleos.web import Handler, WebJob, _jsonable
from eleos.web_inputs import available_models, load_baseline_kit, pick_native_folder
from eleos.projects import CommandSpec, ExecutionPlan, MeasurementPlan, OptimizationMode, PlanOverrides, SessionContract
from eleos.shell.runner import RunResult


@contextmanager
def server(handler, **attributes):
    instance = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    instance.daemon_threads = True
    for key, value in attributes.items():
        setattr(instance, key, value)
    worker = threading.Thread(target=instance.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{instance.server_port}'
    finally:
        instance.shutdown()
        instance.server_close()
        worker.join(timeout=3)


def post(base, path, payload):
    req = Request(base + path, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    try:
        response = urlopen(req, timeout=3)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


def test_kit_is_evidence_preserves_commands_goal_and_paths(tmp_path):
    kit_dir = tmp_path / 'protected kit'
    kit_dir.mkdir()
    manifest = {
        'project_root': '../source', 'goal': 'repair', 'status': 'ready',
        'handoff_file': 'eleos-handoff.md',
        'commands': {'reproducer': {'argv': ['tool', 'argument with spaces'], 'stdin': 'a\nb\n', 'timeout_s': 900}},
    }
    raw = json.dumps(manifest, ensure_ascii=False)
    (kit_dir / 'manifest.json').write_text(raw, encoding='utf-8-sig')
    (kit_dir / 'eleos-handoff.md').write_text('Repair the full workload.\nDo not narrow scope.', encoding='utf-8')
    result = load_baseline_kit(str(kit_dir))
    assert raw in result['context']
    assert 'Repair the full workload.' in result['context']
    assert result['project_dir'] == str((tmp_path / 'source').resolve())
    assert result['goal'] == 'repair'
    assert len(result['sha256']) == 64
    assert not (tmp_path / 'source').exists()  # import never creates/copies/executes


def test_legacy_and_incomplete_kits_are_read_without_claiming_preflight(tmp_path):
    path = tmp_path / 'old-manifest.json'
    path.write_text('{"unusual_command_table": {}, "status": "needs-baseline-work"}')
    result = load_baseline_kit(str(path))
    assert result['status'] == 'needs-baseline-work'
    assert result['goal'] == ''
    assert 'not trust or readiness' in result['context']
    prompt = tmp_path / 'prompt.md'
    prompt.write_text('Optimize the full workload.', encoding='utf-8')
    assert 'Optimize the full workload.' in load_baseline_kit(str(prompt))['context']


@pytest.mark.parametrize('content', ['[]', '{broken', '', 'x' * (512 * 1024 + 1)], ids=['array', 'invalid-json', 'empty', 'oversized'])
def test_bad_kit_rejected(tmp_path, content):
    path = tmp_path / 'manifest.json'
    path.write_text(content)
    with pytest.raises(ValueError):
        load_baseline_kit(str(path))


def test_handoff_cannot_escape_package(tmp_path):
    path = tmp_path / 'manifest.json'
    path.write_text('{"handoff_file":"../outside.txt"}')
    with pytest.raises(ValueError):
        load_baseline_kit(str(path))


def test_models_real_http_auth_sort_deduplicate_errors_and_redirects():
    calls = []

    class Models(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.path, self.headers.get('Authorization')))
            if self.path == '/redirect/models':
                self.send_response(302)
                self.send_header('Location', '/other/models')
                self.end_headers()
                return
            if self.path == '/unauthorized/models':
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'secret-test-key echoed by server')
                return
            body = json.dumps({'data': [{'id': 'z/model'}, {'id': 'a'}, {'id': 'a'}, {'id': None}]}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with server(Models) as base:
        assert available_models(base + '/v1/', 'secret-test-key') == ['a', 'z/model']
        assert calls[-1] == ('/v1/models', 'Bearer secret-test-key')
        with pytest.raises(ValueError, match='401') as error:
            available_models(base + '/unauthorized', 'secret-test-key')
        assert 'secret-test-key' not in str(error.value)
        with pytest.raises(ValueError, match='302'):
            available_models(base + '/redirect', 'secret-test-key')
        assert not any(path == '/other/models' for path, _ in calls)


def test_http_kit_start_passes_evidence_not_contract_and_revalidates_path(tmp_path):
    project = tmp_path / 'source'; project.mkdir()
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'goal': 'repair', 'project_root': str(project)}))
    job = WebJob(tmp_path)
    captured = []
    def start(options):
        captured.append(options)
        return True, 'started'
    with patch.object(job, 'start', side_effect=start), server(Handler, job=job) as base:
        status, preview = post(base, '/api/kit', {'path': str(manifest)})
        assert status == 200 and preview['goal'] == 'repair'
        body = {'project_dir': str(project), 'kit_path': str(manifest), 'model': 'openai/test', 'objective': '', 'api_key': 'test-secret'}
        status, result = post(base, '/api/start', body)
        assert status == 200
        options = captured[0]
        assert options['objective'] == ''
        assert options['project_dir'] == str(project)
        assert '"repair"' in options['initial_context'][0]
        assert 'session_contract' not in options
        manifest.unlink()
        assert post(base, '/api/start', body)[0] == 400
        assert len(captured) == 1
        assert post(base, '/api/start', {**body, 'kit_path': '', 'benchmark_runs': 1.5})[0] == 400
        assert post(base, '/api/start', {**body, 'kit_path': '', 'trial_timeout_s': 'nan'})[0] == 400
        assert post(base, '/api/start', {**body, 'kit_path': ''})[0] == 400


def test_init_input_is_queued_during_inflight_request_and_shared_with_engine(tmp_path):
    async def scenario():
        job = WebJob(tmp_path)
        job.loop = asyncio.get_running_loop()
        job.shutdown = asyncio.Event()
        job.action_lock = asyncio.Lock()
        job.options = {'model': 'openai/test', 'initial_context': ('Goal: repair',)}
        entered = asyncio.Event(); release = asyncio.Event()
        setup = SimpleNamespace(state=SetupState.COLLECTING, start=AsyncMock(return_value=SimpleNamespace(text='hello')))
        config = EngineConfig(project_dir=tmp_path, target='full workload', objective='repair')
        async def respond(text):
            assert '2x speedup' not in text
            entered.set(); await release.wait()
            return SimpleNamespace(text='proposal', config=config)
        setup.respond = respond
        def make_setup(*args, **kwargs):
            setup.user_input = kwargs['user_input']
            assert kwargs['initial_context'] == ('Goal: repair',)
            return setup
        with patch('eleos.web.SetupAssistant', side_effect=make_setup), patch.object(job, '_start_engine_task', new_callable=AsyncMock):
            task = asyncio.create_task(job._initialize())
            await entered.wait()
            await asyncio.wait_for(job.submit_input('preserve the full scale'), 1)
            assert not task.done()
            assert setup.user_input.has_pending()
            release.set()
            for _ in range(10):
                await asyncio.sleep(0)
                if job.engine:
                    break
            assert job.engine.user_input is setup.user_input
            assert job.engine.user_input.drain() == ['preserve the full scale']
            job.shutdown.set(); await task
    asyncio.run(scenario())


def test_state_names_and_key_redaction(tmp_path):
    assert _jsonable(AgentState.DONE) == 'done'
    job = WebJob(tmp_path)
    job.options = {'api_key': 'private-test-key'}
    job._fail(ValueError('private-test-key failed'))
    assert 'private-test-key' not in json.dumps(job.snapshot())


def test_web_round_history_records_purpose_direction_and_result(tmp_path):
    job = WebJob(tmp_path)
    job._record_round_event({
        'ui_event': 'round_start',
        'round': 3,
        'purpose': 'optimize',
        'direction': 'Reuse the prepared lookup table for repeated samples.',
        'hypothesis_id': 'h-3',
    })
    job._record_round_event({
        'ui_event': 'round_result',
        'round': 3,
        'purpose': 'optimize',
        'direction': 'Reuse the prepared lookup table for repeated samples.',
        'hypothesis_id': 'h-3',
        'outcome': 'accepted',
        'success': True,
        'summary': 'The lookup table reduced repeated work while preserving output.',
        'description': 'Candidate passed validation.',
        'time_s': 9.5,
        'baseline_time_s': 10.0,
        'best_time_s': 9.5,
    })
    rounds = job.snapshot()['rounds']
    assert len(rounds) == 1
    assert rounds[0]['round'] == 3
    assert rounds[0]['purpose'] == 'optimize'
    assert rounds[0]['status'] == 'accepted'
    assert rounds[0]['result'].startswith('The lookup table')
    assert rounds[0]['time_s'] == 9.5


def test_web_setup_history_includes_command_and_result_diagnostics(tmp_path):
    job = WebJob(tmp_path)
    job.options = {"api_key": "private-test-key"}
    job.progress(SetupProgress(
        kind="tool_call",
        request_sequence=4,
        phase="contract recovery",
        tool_name="run_contract_command",
        arguments={"command": {
            "label": "rebuild target",
            "argv": ["cmake", "--build", "build"],
            "cwd": "G:/project",
        }},
    ))
    job.progress(SetupProgress(
        kind="tool_result",
        request_sequence=4,
        phase="contract recovery",
        tool_name="run_contract_command",
        result_chars=120,
        result_preview="exit=1 timed_out=False\nstderr tail:\nninja: build.ninja missing",
    ))
    text = "\n".join(row["text"] for row in job.logs)
    assert "cmake --build build" in text
    assert "ninja: build.ninja missing" in text


def test_web_session_creates_durable_init_transcript_before_agent(tmp_path):
    job = WebJob(tmp_path)
    with patch.object(job, '_thread_main'):
        ok, _ = job.start({
            'project_dir': str(tmp_path),
            'model': 'openai/test',
            'objective': 'diagnose the workload',
            'api_key': 'private-test-key',
        })
    assert ok and job.session_id
    job.log('contract submission failed: evidence must be nested under measurement')
    snapshot = job.snapshot()
    archive = Path(snapshot['archive_dir'])
    transcript = Path(snapshot['transcript_path'])
    assert archive.is_dir()
    assert transcript == archive / 'transcript.jsonl'
    content = transcript.read_text(encoding='utf-8')
    assert 'evidence must be nested under measurement' in content
    assert 'private-test-key' not in content


def test_web_session_start_serializes_plan_overrides_in_init_transcript(tmp_path):
    job = WebJob(tmp_path)
    with patch.object(job, '_thread_main'):
        ok, _ = job.start({
            'project_dir': tmp_path,
            'model': 'openai/test',
            'objective': 'diagnose the workload',
            'plan_overrides': PlanOverrides(
                build_commands=('python',),
                reset_paths=('.eleos/measurements/sample',),
            ),
        })
    assert ok
    content = Path(job.snapshot()['transcript_path']).read_text(encoding='utf-8')
    assert 'plan_overrides' in content
    assert 'reset_paths' in content
    assert '.eleos/measurements/sample' in content


@pytest.mark.parametrize(("effort", "observer"), [("high", None), (None, "observer-only")])
def test_web_resume_uses_selected_model_on_first_request_and_next_checkpoint(tmp_path, effort, observer):
    async def scenario():
        command = CommandSpec((sys.executable, "-c", "raise AssertionError('unexpected workload')"))
        plan = ExecutionPlan(target="fixture", run=command, measurement_plan=MeasurementPlan((command,)))
        contract = SessionContract(plan=plan, mode=OptimizationMode.RUNTIME, objective="2x speedup")
        original = Agent(
            target="fixture", project_dir=tmp_path, session_contract=contract,
            model="openai/sol", reasoning_effort="medium", observer_model=observer, benchmark_runs=1,
            initial_baseline=RunResult(stdout="stable", stderr="", exit_code=0, wall_time_s=2),
        )
        await original.run(pause_after_baseline=True)
        job = WebJob(tmp_path)
        with patch.object(job, "_thread_main"):
            ok, _ = job.start({
                "resume": original.session_id, "model": "openai/astra", "reasoning_effort": effort,
            })
            assert ok
            job.thread.join()
        job.shutdown = asyncio.Event()

        async def run_resumed_engine():
            await job.engine.run()
            job.shutdown.set()

        answer = CompletionResult(content="BLOCKED: Required external fixture is unavailable.")
        with patch.object(job, "_start_engine_task", run_resumed_engine), patch.object(
            Agent, "_complete_with_progress", new_callable=AsyncMock, return_value=answer,
        ) as provider:
            await job._initialize()
        provider.assert_awaited_once()
        assert provider.await_args.kwargs["model"] == "openai/astra"
        assert provider.await_args.kwargs["reasoning_effort"] == effort
        assert job.session_id == original.session_id
        checkpoint = job.artifacts.read_checkpoint()
        assert checkpoint["config"]["model"] == "openai/astra"
        assert checkpoint["config"]["observer_model"] == (observer or "openai/astra")
        assert checkpoint["config"]["reasoning_effort"] == effort
        assert checkpoint["agent"]["state"]["best_time_s"] == 2
        manifest, = job.artifacts.list_sessions(tmp_path)
        assert manifest["metadata"]["model"] == "openai/astra"
        assert manifest["resume_history"][-1]["reasoning_effort"] == effort
    asyncio.run(scenario())


def test_artifact_endpoint_serves_init_transcript(tmp_path):
    job = WebJob(tmp_path)
    with patch.object(job, '_thread_main'):
        job.start({'project_dir': str(tmp_path), 'model': 'openai/test', 'objective': 'x'})
    job.log('init diagnostic')
    with server(Handler, job=job) as base:
        response = urlopen(base + '/api/artifact?name=transcript.jsonl', timeout=3)
        with response:
            assert response.status == 200
            assert 'init diagnostic' in response.read().decode('utf-8')


def test_exploration_endpoint_loads_selected_archive_and_checkpoint_ledger(tmp_path):
    from eleos.core.hypotheses import HypothesisLibrary, HypothesisRecord
    from eleos.core.session_artifacts import SessionArtifacts
    root = tmp_path / "archive-project"
    archive = SessionArtifacts(root, {})
    HypothesisLibrary(root).save(HypothesisRecord(
        hypothesis_id=archive.session_id + "-h0001", session_id=archive.session_id,
        sequence=1, target="input", optimization_mode="runtime", objective="measure",
        direction="Previous observation", status="diagnosed", description="observation survived",
    ))
    path = "/api/exploration?" + urlencode({"project_dir": str(root), "session_id": archive.session_id})
    with server(Handler, job=WebJob(tmp_path)) as base:
        archive.write_json("checkpoint.json", {"agent": {"hypothesis_sequence": 1}})
        with urlopen(base + path, timeout=3) as res:
            data = json.load(res)
        assert data["tree"] is None and data["legacy"][0]["outcome"] == "observation survived"
        archive.write_json("checkpoint.json", {"agent": {
            "flexible_accepted_ledger": [{"version": 1, "time_s": 38.5, "speedup": 1.56, "files": ["hot.cpp"], "summary": "v1 win"}],
            "flexible_rejected_ledger": [{"kind": "reverted", "after_v": 1, "files": ["tmp.cpp"], "reverted": True, "reason": "slower"}],
        }})
        with urlopen(base + path, timeout=3) as res:
            ledger_data = json.load(res)
        assert ledger_data["checkpoints"][0]["version"] == 1
        assert ledger_data["rejected"][0]["reverted"] is True


def test_native_folder_picker_uses_windows_dialog_without_touching_selected_path(monkeypatch):
    class Result:
        returncode = 0
        stdout = 'G:\\workspace\\project\r\n'
        stderr = ''

    calls = []
    monkeypatch.setattr('eleos.web_inputs.os.name', 'nt')
    monkeypatch.setattr('eleos.web_inputs.subprocess.run', lambda *args, **kwargs: (calls.append((args, kwargs)) or Result()))
    assert pick_native_folder('project') == 'G:\\workspace\\project'
    command = calls[0][0][0]
    assert command[0].endswith('WindowsPowerShell\\v1.0\\powershell.exe')
    assert '-STA' in command and '-WindowStyle' in command
    assert 'FolderBrowserDialog' in command[-1]
    assert 'G:\\workspace' not in command[-1]


def test_native_folder_picker_cancel_and_bad_kind(monkeypatch):
    class Result:
        returncode = 0
        stdout = ''
        stderr = ''
    monkeypatch.setattr('eleos.web_inputs.os.name', 'nt')
    monkeypatch.setattr('eleos.web_inputs.subprocess.run', lambda *args, **kwargs: Result())
    assert pick_native_folder('kit') is None
    with pytest.raises(ValueError, match='未知'):
        pick_native_folder('other')


def test_folder_picker_endpoint_returns_selected_path(tmp_path):
    job = WebJob(tmp_path)
    with patch('eleos.web.pick_native_folder', return_value='G:\\kits\\baseline'), server(Handler, job=job) as base:
        status, result = post(base, '/api/pick-folder', {'kind': 'kit'})
    assert status == 200
    assert result == {'path': 'G:\\kits\\baseline', 'cancelled': False}


def test_web_waits_for_preflight_before_engine_and_does_not_cancel_on_input(tmp_path):
    async def scenario():
        job = WebJob(tmp_path)
        job.loop = asyncio.get_running_loop(); job.shutdown = asyncio.Event(); job.action_lock = asyncio.Lock()
        job.options = {'model': 'test', 'objective': '2x speedup'}
        entered = asyncio.Event(); release = asyncio.Event()
        setup = SimpleNamespace(state=SetupState.AWAITING_PREFLIGHT, start=AsyncMock(return_value=SimpleNamespace(text='hello')))
        setup.respond = AsyncMock(return_value=SimpleNamespace(text='proposal', config=None))
        config = EngineConfig(project_dir=tmp_path, target='workload')
        async def preflight():
            entered.set(); await release.wait()
            assert setup.user_input.drain() == ['new evidence during preflight']
            return SimpleNamespace(text='verified', config=config)
        setup.run_preflight = preflight
        def make_setup(*args, **kwargs):
            setup.user_input = kwargs['user_input']; return setup
        with patch('eleos.web.SetupAssistant', side_effect=make_setup), patch.object(job, '_start_engine_task', new_callable=AsyncMock) as start:
            task = asyncio.create_task(job._initialize())
            await entered.wait()
            assert job.engine is None and not start.called
            await asyncio.wait_for(job.submit_input('new evidence during preflight'), 1)
            assert not task.done() and not start.called
            release.set()
            for _ in range(10):
                await asyncio.sleep(0)
                if start.called:
                    break
            assert start.await_count == 1
            job.shutdown.set(); await task
    asyncio.run(scenario())
