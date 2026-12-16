"""Start the self-contained GraphLec evaluation mode and open its comparison page."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
from urllib.request import urlopen
import webbrowser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.getenv("GRAPHLEC_EVALUATION_PORT", "8780")))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    url = f"http://127.0.0.1:{args.port}/"
    with socket.socket() as sock:
        running = sock.connect_ex(("127.0.0.1", args.port)) == 0
    if not running:
        subprocess.run(
            ["docker", "compose", "-f", "compose.evaluation.yml", "up", "--build", "--wait"],
            cwd=Path(__file__).resolve().parent, check=True,
            env=dict(os.environ, GRAPHLEC_EVALUATION_PORT=str(args.port)),
        )
    try:
        with urlopen(url + "api/evaluation", timeout=5) as response:
            if not isinstance(json.load(response), list):
                raise ValueError("Unexpected server")
        with urlopen(url, timeout=5) as response:
            if response.headers.get_content_type() != "text/html":
                raise ValueError("Missing comparison page")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{url} 비교 화면을 열 수 없습니다. 실행 상태와 포트를 확인하세요.") from exc
    print(url)
    if not args.no_browser:
        webbrowser.open(url)


if __name__ == "__main__":
    main()
