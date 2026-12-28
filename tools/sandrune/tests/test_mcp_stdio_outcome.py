"""Never replay a stdio MCP tool when its execution outcome is unknown."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

# Support the same direct unittest discovery as the other planner tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcp_bridge  # noqa: E402

SERVER = """
import json, os, pathlib, sys
ledger = pathlib.Path(sys.argv[1])
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get('method')
    if method == 'notifications/initialized':
        continue
    if method == 'initialize':
        result = {'protocolVersion':'2025-03-26','capabilities':{'tools':{}}}
    elif method == 'tools/call':
        name = msg['params']['name']
        if name == 'record':
            with ledger.open('a') as f:
                f.write('recorded\\n')
                f.flush()
                os.fsync(f.fileno())
            if len(ledger.read_text().splitlines()) == 1:
                os._exit(0)  # side effect committed, response not transmitted
        result = {'content':[{'type':'text','text':'ok'}]}
    else:
        result = {}
    print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':result}),flush=True)
"""

class TestMCPStdioOutcome(unittest.TestCase):
    def test_unknown_outcome_does_not_replay_warm_tool_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.addCleanup(mcp_bridge.close_stdio_sessions)
            root=Path(tmp)
            script=root/'server.py'
            ledger=root/'ledger.txt'
            cfg=root/'servers.json'
            script.write_text(SERVER)
            mcp_bridge.save_mcp_server(name='test-outcome',transport='stdio',
                command=sys.executable,args=[str(script),str(ledger)],config_path=cfg)
            self.assertEqual(mcp_bridge.call_mcp_tool('test-outcome','prime',{},config_path=cfg)['text'],'ok')
            result = None
            try:
                result=mcp_bridge.call_mcp_tool('test-outcome','record',{},config_path=cfg)
            except RuntimeError as exc:
                self.assertIn('outcome', str(exc).lower())
            self.assertEqual(ledger.read_text().splitlines(),['recorded'], "tool must not execute twice after losing its result")
            self.assertIsNone(result,"unknown outcome must be reported rather than hidden as success")
            self.assertEqual(mcp_bridge.call_mcp_tool('test-outcome','prime',{},config_path=cfg)['text'],'ok')
            mcp_bridge.close_stdio_sessions()

    def test_write_failure_after_dispatch_does_not_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.addCleanup(mcp_bridge.close_stdio_sessions)
            root = Path(tmp)
            script, ledger, cfg = root/'server.py', root/'ledger.txt', root/'servers.json'
            script.write_text(SERVER)
            mcp_bridge.save_mcp_server(name='test-write-outcome',transport='stdio',
                command=sys.executable,args=[str(script),str(ledger)],config_path=cfg)
            self.assertEqual(mcp_bridge.call_mcp_tool('test-write-outcome','prime',{},config_path=cfg)['text'],'ok')
            original = mcp_bridge._StdioSession._write_json_locked
            injected = False
            def write(session, payload, deadline, secrets_list):
                nonlocal injected
                original(session, payload, deadline, secrets_list)
                if payload.get('method') == 'tools/call' and not injected:
                    injected = True
                    wait_deadline = time.monotonic() + 2
                    while (not ledger.exists() or ledger.read_text().splitlines() != ["recorded"]) and time.monotonic() < wait_deadline:
                        time.sleep(0.01)
                    self.assertEqual(ledger.read_text().splitlines(), ["recorded"], "fixture must observe the completed side effect")
                    raise BrokenPipeError("simulated post-dispatch write failure")
            result = None
            with mock.patch.object(mcp_bridge._StdioSession, '_write_json_locked', write):
                try:
                    result = mcp_bridge.call_mcp_tool('test-write-outcome','record',{},config_path=cfg)
                except (RuntimeError, BrokenPipeError) as exc:
                    self.assertTrue('outcome' in str(exc).lower() or 'simulated' in str(exc).lower())
            self.assertTrue(injected)
            self.assertEqual(ledger.read_text().splitlines(), ['recorded'])
            self.assertIsNone(result)

    def test_blocked_stdin_write_times_out_and_reaps_child(self):
        import errno
        import os
        stalled_server = """
import json, pathlib, sys, time
line = sys.stdin.readline()
msg = json.loads(line)
print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{'protocolVersion':'2025-03-26','capabilities':{'tools':{}}}}), flush=True)
sys.stdin.readline()  # notifications/initialized
pathlib.Path(sys.argv[1]).write_text("ready")
time.sleep(10)  # stop reading stdin so pipe buffer fills
"""
        with tempfile.TemporaryDirectory() as tmp:
            self.addCleanup(mcp_bridge.close_stdio_sessions)
            root = Path(tmp)
            script, ready, cfg = root / 'stalled.py', root / 'ready.txt', root / 'servers.json'
            script.write_text(stalled_server)
            mcp_bridge.save_mcp_server(name='test-stalled', transport='stdio',
                command=sys.executable, args=["-u", str(script), str(ready)], config_path=cfg)
            session = None
            original_init = mcp_bridge._StdioSession.__init__
            def capture_init(self, *args, **kwargs):
                nonlocal session
                original_init(self, *args, **kwargs)
                session = self
            # Fill the child's stdin pipe buffer right before the tools/call write
            # so _write_json_locked hits a real OS write block (never a read timeout).
            original_write = mcp_bridge._StdioSession._write_json_locked
            filled = False
            def fill_then_write(sess, payload, deadline, secrets_list):
                nonlocal filled
                if payload.get('method') == 'tools/call' and not filled:
                    filled = True
                    wait_deadline = time.monotonic() + 2.0
                    while not ready.exists() and time.monotonic() < wait_deadline:
                        time.sleep(0.01)
                    self.assertTrue(ready.exists(), "stalled server did not finish reading handshake")
                    fd = sess._proc.stdin.fileno()
                    os.set_blocking(fd, False)
                    for chunk in (b" " * 65536, b" " * 1024, b" "):
                        for _ in range(1024):
                            try:
                                os.write(fd, chunk)
                            except OSError as exc:
                                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                                    break
                                raise
                    deadline = time.monotonic() + 0.25
                return original_write(sess, payload, deadline, secrets_list)
            with (
                mock.patch.object(mcp_bridge._StdioSession, '__init__', capture_init),
                mock.patch.object(mcp_bridge._StdioSession, '_write_json_locked', fill_then_write),
            ):
                t0 = time.monotonic()
                with self.assertRaises((TimeoutError, RuntimeError)) as ctx:
                    mcp_bridge.call_mcp_tool('test-stalled', 'flood', {'blob': 'x' * 49152}, timeout_s=2.0, config_path=cfg)
            elapsed = time.monotonic() - t0
            self.assertTrue(filled)
            msg = str(ctx.exception).lower()
            self.assertTrue("write timed out" in msg or "before dispatch" in msg, f"expected write timeout, got: {ctx.exception}")
            self.assertLess(elapsed, 1.5, f"blocked stdin write took {elapsed:.2f}s")
            self.assertIsNotNone(session)
            self.assertIsNotNone(session._proc.poll(), "child process must be reaped after write timeout")

    def test_queue_overflow_close_reaps_child_and_closes_pipes(self):
        flood_server = """
import json, sys, time
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get('method') == 'notifications/initialized':
        continue
    if msg.get('method') == 'initialize':
        print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{'protocolVersion':'2025-03-26','capabilities':{'tools':{}}}}), flush=True)
    else:
        for i in range(1060):
            print(json.dumps({'jsonrpc':'2.0','id':100000+i,'result':{'content':[{'type':'text','text':'spam'}]}}), flush=True)
        time.sleep(10)
"""
        with tempfile.TemporaryDirectory() as tmp:
            self.addCleanup(mcp_bridge.close_stdio_sessions)
            root = Path(tmp)
            script, cfg = root / 'flood.py', root / 'servers.json'
            script.write_text(flood_server)
            mcp_bridge.save_mcp_server(name='test-flood', transport='stdio',
                command=sys.executable, args=[str(script)], config_path=cfg)
            session = None
            original_init = mcp_bridge._StdioSession.__init__
            def capture_init(self, *args, **kwargs):
                nonlocal session
                original_init(self, *args, **kwargs)
                session = self
            with mock.patch.object(mcp_bridge._StdioSession, '__init__', capture_init):
                with self.assertRaises((TimeoutError, RuntimeError)):
                    mcp_bridge.call_mcp_tool('test-flood', 'spam', {}, timeout_s=1.0, config_path=cfg)
            self.assertIsNotNone(session)
            deadline = time.monotonic() + 2.0
            while not session._closed and time.monotonic() < deadline:
                time.sleep(0.02)
            session.close()
            self.assertIsNotNone(session._proc.poll(), "child process must be reaped even after reader queue overflow")
            self.assertTrue(session._proc.stdin.closed)
            if not session._reader.is_alive():
                self.assertTrue(session._proc.stdout.closed)

    def test_known_dead_before_dispatch_can_reconnect(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.addCleanup(mcp_bridge.close_stdio_sessions)
            root=Path(tmp)
            script=root/'server.py'
            ledger=root/'ledger.txt'
            cfg=root/'servers.json'
            script.write_text(SERVER)
            mcp_bridge.save_mcp_server(name='test-preflight',transport='stdio',
                command=sys.executable,args=[str(script),str(ledger)],config_path=cfg)
            self.assertEqual(mcp_bridge.call_mcp_tool('test-preflight','prime',{},config_path=cfg)['text'],'ok')
            original=mcp_bridge._STDIO_POOL.acquire
            killed=False
            def acquire(*args):
                nonlocal killed
                session,reused=original(*args)
                if reused and not killed:
                    session._proc.kill()
                    session._proc.wait(timeout=2)
                    killed=True
                return session,reused
            with mock.patch.object(mcp_bridge._STDIO_POOL,'acquire',side_effect=acquire):
                self.assertEqual(mcp_bridge.call_mcp_tool('test-preflight','prime',{},config_path=cfg)['text'],'ok')
            self.assertTrue(killed)
            self.assertFalse(ledger.exists())
            mcp_bridge.close_stdio_sessions()

if __name__=='__main__':
    unittest.main()
