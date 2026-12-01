"""
Thin client. One process per task:
  python3 /app/app.py --find-id find_03 --description "..." --url http://...

ALWAYS writes /app/output/<find-id>_output.json containing exactly:
  {"answer": "value only", "source_urls": ["http://page-the-answer-came-from"]}
or {"answer": "", "source_urls": []} when nothing was found (or anything went wrong).

It talks to the resident server (server.py). If no server is running (for example the
container was started with this command instead of the default CMD), it starts one first.
"""
import argparse, json, os, socket, subprocess, sys, time

SOCK = "/tmp/agent.sock"
PIDFILE = "/tmp/agent.pid"
OUT_DIR = os.environ.get("AGENT_OUT_DIR", "/app/output")
STARTUP_WAIT = float(os.environ.get("AGENT_STARTUP_WAIT", "150"))      # seconds to wait for the model to load
QUESTION_TIMEOUT = float(os.environ.get("AGENT_QUESTION_TIMEOUT", "45"))
HERE = os.path.dirname(os.path.abspath(__file__))
EMPTY = {"answer": "", "citations": []}


def server_alive():
    try:
        os.kill(int(open(PIDFILE).read().strip()), 0)
        return True
    except Exception:
        return False


def start_server():
    log = open("/tmp/server.log", "ab")
    return subprocess.Popen([sys.executable, os.path.join(HERE, "server.py")],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def ask(url, query):
    """Send one question to the server (starting it if needed). Returns {"answer", "citations"}."""
    t0, proc, spawned = time.time(), None, False
    while time.time() - t0 < STARTUP_WAIT:
        c = socket.socket(socket.AF_UNIX)
        try:
            c.connect(SOCK)
        except (FileNotFoundError, ConnectionRefusedError):
            c.close()
            if proc is not None and proc.poll() is not None:
                return dict(EMPTY)                      # the server we started has exited
            if proc is None and not server_alive():
                if spawned:
                    return dict(EMPTY)                  # it died while loading; do not respawn forever
                proc, spawned = start_server(), True
            time.sleep(0.5)
            continue
        try:
            c.settimeout(QUESTION_TIMEOUT)
            c.sendall((json.dumps({"url": url, "query": query}) + "\n").encode())
            return json.loads(c.makefile().readline())
        except Exception:
            return dict(EMPTY)
        finally:
            c.close()
    return dict(EMPTY)


def write_output(find_id, res):
    answer = str(res.get("answer") or "").strip()
    urls = res.get("citations") or res.get("source_urls") or []
    urls = [str(u) for u in urls] if answer else []
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{find_id}_output.json"), "w", encoding="utf-8") as f:
        json.dump({"answer": answer, "source_urls": urls}, f, ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--find-id", "--query-id", dest="find_id", required=True)
    p.add_argument("--description", "--query", dest="description", required=True)
    p.add_argument("--url", default="")
    a, _ = p.parse_known_args()                       # ignore any extra arguments

    res = dict(EMPTY)
    try:
        res = ask(a.url, a.description)
    except Exception:
        pass
    write_output(a.find_id, res)