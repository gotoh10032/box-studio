"""在临时索引中验证启动目录选择和真实 HTTP 切换，不写入源数据。"""
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import server
from core import config, paths, store


def main():
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        paths.DB_DIR = work / "db"
        config.CONFIG_PATH = work / "config.json"
        server.LEGACY_DB_PATH = work / "legacy.sqlite"
        server.READONLY = True
        server._activate_db("")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            subprocess.run(["node", str(APP / "tests" / "dataset-ui.js"),
                            str(httpd.server_port), *sys.argv[1:]], check=True)
        finally:
            httpd.shutdown()
            httpd.server_close()
            store.connect().close()


if __name__ == "__main__":
    main()
