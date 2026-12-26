#!/usr/bin/env python3
"""End-to-end verification for rustdictate against local mock Cohere & Deepgram HTTP servers."""
import argparse
import http.server
import json
import os
import pathlib
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading


class MockState:
    def __init__(self) -> None:
        self.cohere_calls = 0
        self.deepgram_calls = 0
        self.fail_first_cohere_429 = True
        self.last_cohere_auth = ""
        self.last_cohere_body = b""
        self.last_dg_path = ""
        self.last_dg_auth = ""


def start_mock_server(state: MockState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            auth = self.headers.get("Authorization", "")

            if self.path == "/v2/audio/transcriptions":
                state.cohere_calls += 1
                state.last_cohere_auth = auth
                state.last_cohere_body = body
                if state.fail_first_cohere_429:
                    state.fail_first_cohere_429 = False
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"message":"rate limited"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"text":"hello from cohere transcribe two"}')
                return

            if self.path.startswith("/v1/listen"):
                state.deepgram_calls += 1
                state.last_dg_path = self.path
                state.last_dg_auth = auth
                assert body[:4] == b"RIFF", "Expected WAV body for Deepgram"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    b'{"results":{"channels":[{"alternatives":[{"transcript":"hello from deepgram nova three"}]}]}}'
                )
                return

            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def make_wav_file(path: pathlib.Path) -> None:
    samples = [0] * 1600
    data = struct.pack("<" + "h" * len(samples), *samples)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        len(data),
    )
    path.write_bytes(hdr + data)


def run_cmd(cmd: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", required=True)
    args = parser.parse_args()

    bin_path = pathlib.Path(args.bin)
    if not bin_path.exists():
        raise SystemExit(f"Missing binary: {bin_path}")

    # Static hook-free check
    for src in pathlib.Path("src").rglob("*.rs"):
        if "WH_KEYBOARD_LL" in src.read_text(encoding="utf-8"):
            raise RuntimeError(f"Forbidden WH_KEYBOARD_LL found in {src}")

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="verify-rustdictate-"))
    state = MockState()
    server, port = start_mock_server(state)
    try:
        wav_path = tmp / "sample.wav"
        make_wav_file(wav_path)
        cfg_path = tmp / "config.toml"
        cfg_path.write_text(
            '[stt]\nprovider = "cohere"\n[cohere]\napi_key = "mock-cohere-key"\nmodel = "cohere-transcribe-2.0"\nlanguage = "en"\n[deepgram]\napi_key = "mock-dg-key"\nmodel = "nova-3"\nlanguage = "en"\nkeyterms = ["Claude Code"]\n',
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["RUSTDICTATE_CONFIG"] = str(cfg_path)
        env["COHERE_BASE_URL"] = f"http://127.0.0.1:{port}"
        env["DEEPGRAM_BASE_URL"] = f"http://127.0.0.1:{port}"

        v = run_cmd([str(bin_path), "--version"], env).stdout.strip()
        assert v.startswith("rustdictate "), f"Bad version: {v}"
        doc = run_cmd([str(bin_path), "--doctor"], env).stdout.strip()
        assert "hook_free=true" in doc and "aec3_echo_cancel=true" in doc and "cohere_key=true" in doc and "deepgram_key=true" in doc
        st = run_cmd([str(bin_path), "--self-test"], env).stdout.strip()
        assert "self-test ok" in st and "aec3_db=" in st

        # 1. Cohere Transcribe 2 (with 429 retry recovery)
        r_cohere = run_cmd(
            [str(bin_path), "--transcribe", str(wav_path), "--provider", "cohere", "--lang", "en"],
            env,
        ).stdout.strip()
        assert r_cohere == "hello from cohere transcribe two", r_cohere
        assert state.cohere_calls == 2
        assert state.last_cohere_auth == "Bearer mock-cohere-key"
        assert b"cohere-transcribe-2.0" in state.last_cohere_body
        assert b"RIFF" in state.last_cohere_body

        # 2. Deepgram Nova-3
        r_dg = run_cmd(
            [str(bin_path), "--transcribe", str(wav_path), "--provider", "deepgram", "--lang", "de"],
            env,
        ).stdout.strip()
        assert r_dg == "hello from deepgram nova three", r_dg
        assert state.deepgram_calls == 1
        assert state.last_dg_auth == "Token mock-dg-key"
        assert "model=nova-3" in state.last_dg_path
        assert "language=de" in state.last_dg_path
        assert "keyterm=Claude%20Code" in state.last_dg_path

        print(f"PASS verify-rustdictate ({platform.system()}): Cohere + Deepgram mock E2E verified.")
        return 0
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
