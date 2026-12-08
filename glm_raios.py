#!/usr/bin/env python3
"""
glm_raios.py  ·  Raios REAIS para o mapa Chuvento

Baixa, a cada ~30 s, os arquivos mais recentes do GLM (Geostationary Lightning Mapper)
do satélite GOES-19 (GOES East, NOAA), pega só os raios da América do Sul e grava
um arquivo leve  raios.json  que o mapa lê. Também serve esse arquivo em
http://localhost:8765/raios.json  (com CORS liberado), para o mapa abrir direto do PC.

Instalação (uma vez):
    pip install netCDF4 numpy

Uso:
    python glm_raios.py                  # roda sem parar (Ctrl+C para sair)
    python glm_raios.py --uma-vez        # baixa a janela, grava raios.json e sai
    python glm_raios.py --janela 60      # guarda 60 min de raios em vez de 30
    python glm_raios.py --sem-servidor   # só grava o arquivo (para você hospedar em outro lugar)
    python glm_raios.py --completo       # não agrupa os raios antigos (arquivo bem maior)

Na internet (ex.: Render): crie um "Web Service" com Build Command  pip install -r requirements.txt
e Start Command  python glm_raios.py . O script usa sozinho a porta PORT do Render e responde em
/raios.json (já com gzip e CORS liberado).

Fonte dos dados: GOES-R Series GLM L2 LCFA, NOAA/NCEI (acesso livre).
Cite sempre: "Raios: GOES-R GLM, NOAA/NCEI".
"""
import argparse
import gzip
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UTC = timezone.utc
PREFIXO = "GLM-L2-LCFA"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
# América do Sul (mesma área do mapa)
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = -56.5, 13.5, -82.5, -33.0
MAX_RAIOS = 150000
ESTADO = {"json": b"", "gz": b""}   # último raios.json, em memória, para o servidor responder rápido


def agora():
    return datetime.now(UTC)


def log(msg):
    print(agora().strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- rede
def http_get(url, tentativas=3, timeout=30):
    ultimo = None
    for i in range(tentativas):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "chuvento-glm/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            ultimo = e
            time.sleep(1.5 * (i + 1))
    raise ultimo


def listar(base, prefixo):
    """Lista as chaves (arquivos) de um prefixo do bucket público da AWS."""
    chaves, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefixo}
        if token:
            q["continuation-token"] = token
        xml = http_get(base + "/?" + urllib.parse.urlencode(q))
        raiz = ET.fromstring(xml)
        chaves += [c.find(NS + "Key").text for c in raiz.findall(NS + "Contents")]
        if raiz.findtext(NS + "IsTruncated") == "true":
            token = raiz.findtext(NS + "NextContinuationToken")
        else:
            return chaves


def inicio_do_arquivo(chave):
    """..._s20263421430000_e... -> datetime UTC do início da observação (20 s)."""
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", chave)
    if not m:
        return None
    ano, doy, hh, mm, ss = map(int, m.groups())
    return datetime(ano, 1, 1, tzinfo=UTC) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)


def prefixos_da_janela(janela_min):
    """Prefixos AAAA/DDD/HH cobrindo a janela inteira."""
    fim = agora()
    t = (fim - timedelta(minutes=janela_min + 2)).replace(minute=0, second=0, microsecond=0)
    out = []
    while t <= fim:
        out.append("%s/%04d/%03d/%02d/" % (PREFIXO, t.year, t.timetuple().tm_yday, t.hour))
        t += timedelta(hours=1)
    return out


# ---------------------------------------------------------------- leitura do arquivo
def epoca_base(unidades):
    """'seconds since 2000-01-01 12:00:00' -> época unix da base (ou None)."""
    m = re.search(r"since\s+(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2}):(\d{2}))?", unidades or "")
    if not m:
        return None
    a, mo, d, h, mi, s = [int(x) if x else 0 for x in m.groups()]
    return datetime(a, mo, d, h, mi, s, tzinfo=UTC).timestamp()


def ler_raios(dados, chave):
    """Devolve lista [lat, lon, epoca_s] dos raios de um arquivo GLM L2 LCFA, só da América do Sul."""
    import numpy as np
    from netCDF4 import Dataset

    ini = inicio_do_arquivo(chave)
    t_arq = (ini.timestamp() + 10) if ini else time.time()
    ds = Dataset("glm.nc", mode="r", memory=dados)
    try:
        v = ds.variables
        lat = np.ma.filled(v["flash_lat"][:].astype("float64"), np.nan)
        lon = np.ma.filled(v["flash_lon"][:].astype("float64"), np.nan)
        if lat.size == 0:
            return []
        off_v = v["flash_time_offset_of_first_event"]
        off = np.ma.filled(off_v[:].astype("float64"), np.nan)
        base = epoca_base(getattr(off_v, "units", ""))
        ok = np.isfinite(lat) & np.isfinite(lon)
        if "flash_quality_flag" in v:
            q = np.ma.filled(v["flash_quality_flag"][:], 1)
            ok &= (q == 0)
        ok &= (lat >= LAT_MIN) & (lat <= LAT_MAX) & (lon >= LON_MIN) & (lon <= LON_MAX)
        saida = []
        for la, lo, of in zip(lat[ok], lon[ok], off[ok]):
            ts = (base + of) if (base is not None and np.isfinite(of)) else t_arq
            if abs(ts - t_arq) > 300:      # relógio estranho no arquivo: usa a hora do arquivo
                ts = t_arq
            saida.append([round(float(la), 2), round(float(lo), 2), int(ts)])
        return saida
    finally:
        ds.close()


# ---------------------------------------------------------------- laço principal
class Coletor:
    def __init__(self, bucket, janela_min, saida, completo=False):
        self.completo = completo
        self.base = "https://%s.s3.amazonaws.com" % bucket
        self.janela = janela_min * 60
        self.saida = saida
        self.feitos = set()
        self.raios = {}            # (lat, lon, ts) -> [lat, lon, ts]
        self.ultimo_arquivo = None

    def novos_arquivos(self):
        corte = agora() - timedelta(seconds=self.janela)
        todos = []
        for p in prefixos_da_janela(self.janela // 60):
            try:
                todos += listar(self.base, p)
            except Exception as e:
                log("aviso: não consegui listar %s (%s)" % (p, e))
        novos = []
        for k in sorted(todos):
            t = inicio_do_arquivo(k)
            if t and t >= corte and k not in self.feitos:
                novos.append(k)
        return novos

    def baixa(self, chave):
        try:
            return chave, http_get(self.base + "/" + urllib.parse.quote(chave))
        except Exception as e:
            log("aviso: falha ao baixar %s (%s)" % (chave.split("/")[-1][:60], e))
            return chave, None

    def ciclo(self):
        novos = self.novos_arquivos()
        total_novos = 0
        if novos:
            # baixa em paralelo, mas LÊ um por vez: a biblioteca NetCDF4 não é segura com várias threads
            with ThreadPoolExecutor(max_workers=6) as ex:
                for chave, dados in ex.map(self.baixa, novos):
                    if dados is None:
                        continue
                    try:
                        lista = ler_raios(dados, chave)
                    except Exception as e:
                        log("aviso: não consegui ler %s (%s)" % (chave.split("/")[-1][:60], e))
                        continue
                    self.feitos.add(chave)
                    self.ultimo_arquivo = chave.split("/")[-1]
                    for f in lista:
                        k = (f[0], f[1], f[2])
                        if k not in self.raios:
                            self.raios[k] = f
                            total_novos += 1
        limite = time.time() - self.janela
        self.raios = {k: f for k, f in self.raios.items() if f[2] >= limite}
        if len(self.raios) > MAX_RAIOS:
            manter = sorted(self.raios.values(), key=lambda f: f[2])[-MAX_RAIOS:]
            self.raios = {(f[0], f[1], f[2]): f for f in manter}
        self.feitos = {k for k in self.feitos if (inicio_do_arquivo(k) or agora()) >= agora() - timedelta(seconds=self.janela + 300)}
        self.grava()
        log("+%d raios novos · %d na janela · último arquivo: %s" % (total_novos, len(self.raios), self.ultimo_arquivo or "-"))

    def publicos(self):
        """Raios dos últimos 5 min em detalhe; os mais antigos agrupados (1 por ~11 km e 2 min) para o arquivo ficar leve."""
        todos = sorted(self.raios.values(), key=lambda f: f[2])
        if self.completo:
            return todos
        corte, vistos, saida = time.time() - 300, set(), []
        for f in reversed(todos):
            if f[2] >= corte:
                saida.append(f)
                continue
            k = (round(f[0] * 10), round(f[1] * 10), f[2] // 120)
            if k not in vistos:
                vistos.add(k)
                saida.append(f)
        saida.sort(key=lambda f: f[2])
        return saida

    def grava(self):
        doc = {
            "gerado": int(time.time()),
            "fonte": "GOES-R GLM (GOES-19), NOAA/NCEI",
            "janela_s": self.janela,
            "raios": self.publicos(),
        }
        corpo = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        ESTADO["json"], ESTADO["gz"] = corpo, gzip.compress(corpo, 6)
        tmp = self.saida + ".tmp"
        with open(tmp, "wb") as f:
            f.write(corpo)
        os.replace(tmp, self.saida)


# ---------------------------------------------------------------- servidor (CORS + gzip)
class Servidor(BaseHTTPRequestHandler):
    def _responde(self, codigo, corpo, tipo="application/json", gz=False, so_cabecalho=False):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "public, max-age=10")
        self.send_header("Vary", "Accept-Encoding")
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        if not so_cabecalho:
            self.wfile.write(corpo)

    def _atende(self, so_cabecalho=False):
        caminho = self.path.split("?")[0]
        if caminho == "/raios.json":
            if not ESTADO["json"]:
                return self._responde(503, b'{"carregando":true}', so_cabecalho=so_cabecalho)
            if "gzip" in self.headers.get("Accept-Encoding", ""):
                return self._responde(200, ESTADO["gz"], gz=True, so_cabecalho=so_cabecalho)
            return self._responde(200, ESTADO["json"], so_cabecalho=so_cabecalho)
        if caminho in ("/", "/saude"):
            return self._responde(200, b"ok", "text/plain", so_cabecalho=so_cabecalho)
        self._responde(404, b"nao encontrado", "text/plain", so_cabecalho=so_cabecalho)

    def do_GET(self):
        self._atende()

    def do_HEAD(self):
        self._atende(True)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def log_message(self, *a):
        pass


def inicia_servidor(host, porta):
    srv = ThreadingHTTPServer((host, porta), Servidor)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log("servidor: http://%s:%d/raios.json" % ("localhost" if host in ("127.0.0.1", "0.0.0.0") else host, porta))


def main():
    ap = argparse.ArgumentParser(description="Raios reais (GOES-19 GLM) para o mapa Chuvento")
    ap.add_argument("--saida", default="raios.json", help="arquivo de saída (padrão: raios.json)")
    ap.add_argument("--janela", type=int, default=30, help="minutos de raios guardados (padrão: 30)")
    ap.add_argument("--intervalo", type=int, default=30, help="segundos entre atualizações (padrão: 30)")
    ap.add_argument("--porta", type=int, default=int(os.environ.get("PORT", 8765)), help="padrão: variável PORT (Render) ou 8765")
    ap.add_argument("--host", default="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1", help="0.0.0.0 abre para a rede/internet")
    ap.add_argument("--completo", action="store_true", help="não agrupa raios antigos (arquivo maior)")
    ap.add_argument("--bucket", default="noaa-goes19", help="bucket da NOAA (padrão: noaa-goes19 = GOES East)")
    ap.add_argument("--sem-servidor", action="store_true")
    ap.add_argument("--uma-vez", action="store_true")
    a = ap.parse_args()

    try:
        import netCDF4, numpy  # noqa: F401
    except ImportError:
        sys.exit("Faltam as bibliotecas. Rode:  pip install netCDF4 numpy")

    saida = os.path.abspath(a.saida)
    c = Coletor(a.bucket, a.janela, saida, a.completo)
    if not a.sem_servidor and not a.uma_vez:
        inicia_servidor(a.host, a.porta)
    log("coletando raios do %s · janela %d min · Ctrl+C para parar" % (a.bucket, a.janela))
    while True:
        t0 = time.time()
        try:
            c.ciclo()
        except Exception as e:  # nunca derruba o laço
            log("erro no ciclo: %s" % e)
        if a.uma_vez:
            break
        time.sleep(max(5, a.intervalo - (time.time() - t0)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nencerrado.")
