"""Open the existing local dashboard or launch a hidden, read-only server."""
import argparse
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time
import webbrowser


HERE = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8765
URL = f"http://{HOST}:{PORT}/"


def ready():
    """Probe loopback directly, without consulting system proxies or redirecting."""
    # Windows can take roughly two seconds to report a refused loopback port.
    connection = http.client.HTTPConnection(HOST, PORT, timeout=5)
    try:
        connection.request("GET", "/api/status")
        response = connection.getresponse()
        if response.status == 503:
            return None
        if response.status == 200:
            data = json.loads(response.read(4 * 1024**2))
            if (isinstance(data, dict) and isinstance(data.get("models"), list)
                    and isinstance(data.get("queue"), dict) and "bicubic" in data):
                return True
    except ConnectionRefusedError:
        return False
    except (ValueError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    raise RuntimeError("端口 8765 已被其他服务占用，未启动或修改任何服务。")


def ensure_server():
    state = ready()
    if state:
        return
    logfile = HERE / "server.log"
    process = None
    if state is False:
        with logfile.open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, "-B", "-u", str(HERE / "server.py"), "--port", str(PORT)],
                cwd=HERE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        time.sleep(.2)
        if ready():
            # Concurrent double-clicks may race. Only record the surviving child.
            if process is not None and process.poll() is None:
                (HERE / "server.pid").write_text(str(process.pid), encoding="ascii")
            return
        if process is not None and process.poll() is not None:
            break
    raise RuntimeError(f"看板服务未就绪，请查看 {logfile}")


def ensure_samples():
    from update_samples import outstanding, ready as available, worker_active, RUN
    pending = outstanding()
    if not pending or not (worker_active(RUN) or any(available(n) for n in pending)):
        return
    with (HERE / "samples.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, "-B", "-u", str(HERE / "update_samples.py"), "--watch"],
            cwd=HERE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Start without opening the browser.")
    args = parser.parse_args()
    try:
        ensure_server()
        print(URL)
        try:
            ensure_samples()
        except (OSError, ValueError, ImportError) as exc:
            print("样本自动更新暂不可用", exc, file=sys.stderr)
        if not args.no_browser and not webbrowser.open(URL):
            raise RuntimeError(f"看板已启动，请在浏览器中访问 {URL}")
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
