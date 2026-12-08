"""``g1 start --sim`` driven without a terminal, for tests/twin/test_start_dds.py: its own process (the
SDK's DDS setup is one per process), the session opened as start_main opens it, a scripted person at
the console (yes to the start, then each line once the one before has been handled).

    python -m tests.twin.start_sim_driver MODE KNOWLEDGE_DIR LINE...
"""
import sys
import threading
import time
from contextlib import ExitStack


def main(mode: str, knowledge_dir: str, lines: list[str]) -> int:
    from g1 import vlm
    from g1.agent import task
    vlm.DOTENV = vlm.Path(knowledge_dir) / "no.env"                     # no models, no keys: typed lines only
    task.code_snapshot = lambda root=None: {"head": "test", "snapshot": "test", "ref": None}
    from g1.console import Console, open_session
    from g1.knowledge import Knowledge
    with ExitStack() as stack:
        session, banner, twin = open_session(mode, sim=True, stack=stack, knowledge=Knowledge(knowledge_dir))
        console = Console(session)
        handled = threading.Semaphore(0)
        handle = session.handle

        def counted(cmd):
            try:
                handle(cmd)
            finally:
                handled.release()
        session.handle = counted

        def person():
            t0 = time.monotonic()
            while not console.asking:                                   # the start's question
                if time.monotonic() - t0 > 60:
                    raise SystemExit("never asked to start")
                time.sleep(0.05)
            console.submit("y")
            while not session.started.is_set():
                time.sleep(0.05)
            for line in lines:
                print(f">>> {line}", flush=True)
                queued = session.events.qsize()
                console.submit(line)
                if session.events.qsize() > queued:                     # the session handles it: wait for it
                    if not handled.acquire(timeout=120):
                        print(f">>> {line}: not handled in 120 s", flush=True)
                        console.request_quit("timeout")
                        return
            console.request_quit("the script ended")
        print(banner, flush=True)
        session.started = threading.Event()
        threading.Thread(target=person, daemon=True).start()
        if not session.start():
            print("not started")
            return 1
        session.started.set()
        session.run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
