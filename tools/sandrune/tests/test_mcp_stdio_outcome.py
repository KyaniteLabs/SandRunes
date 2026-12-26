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
            def write(session, payload):
                nonlocal injected
                original(session, payload)
                if payload.get('method') == 'tools/call' and not injected:
                    injected = True
                    deadline = time.monotonic() + 2
                    while (not ledger.exists() or ledger.read_text().splitlines() != ["recorded"]) and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertEqual(ledger.read_text().splitlines(), ["recorded"], "fixture must observe the completed side effect")
                    raise BrokenPipeError("simulated post-dispatch write failure")
            result = None
            with mock.patch.object(mcp_bridge._StdioSession, '_write_json_locked', write):
                try:
                    result = mcp_bridge.call_mcp_tool('test-write-outcome','record',{},config_path=cfg)
                except RuntimeError as exc:
                    self.assertIn('outcome', str(exc).lower())
            self.assertTrue(injected)
            self.assertEqual(ledger.read_text().splitlines(), ['recorded'])
            self.assertIsNone(result)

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
