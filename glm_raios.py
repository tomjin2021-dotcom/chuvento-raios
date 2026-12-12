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

Também faz o CACHE DO OPEN-METEO: o mapa pede a previsão em /v1/forecast neste servidor, que guarda
a resposta (padrão: 6 h) e a entrega a todos os visitantes. Assim o site gasta poucas chamadas do
Open-Meteo, não importa quantas pessoas abram o mapa. Variáveis de ambiente (opcionais):
    OM_TTL_MIN=360         minutos que uma resposta vale (padrão 360)
    OM_ORCAMENTO_DIA=7000  máximo de "chamadas" ao Open-Meteo por dia (a cota gratuita é 10.000)
    OM_IP_POR_HORA=60      pedidos novos por visitante por hora
    PREVISAO_PROPRIA=0     desliga a previsão própria (GFS/ECMWF) e volta a usar o Open-Meteo
    OM_UPSTREAM=1          deixa o servidor consultar o Open-Meteo para pedidos que a previsão própria não atende (padrão: desligado)
    OM_API_KEY=...         chave do plano pago do Open-Meteo (usa o servidor dedicado deles; necessária para uso comercial)

Fonte dos dados: GOES-R Series GLM L2 LCFA, NOAA/NCEI (acesso livre).
Cite sempre: "Raios: GOES-R GLM, NOAA/NCEI".
"""
import argparse
import gzip
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UTC = timezone.utc
try:                                   # previsão própria (GFS/NOAA): opcional, precisa de eccodes numpy tzdata
    import previsao_propria as PROPRIA
except Exception as _e:                # sem as bibliotecas: tudo continua indo ao Open-Meteo
    PROPRIA = None
    print("previsão própria desligada (%s: %s)" % (type(_e).__name__, _e), flush=True)
try:                                   # busca de cidades própria (GeoNames): opcional
    import busca_cidades as BUSCA
except Exception as _e:
    BUSCA = None
    print("busca de cidades própria desligada (%s: %s)" % (type(_e).__name__, _e), flush=True)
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



# ---------------------------------------------------------------- cache do Open-Meteo (proxy)
OM_UPSTREAM = os.environ.get("OM_UPSTREAM", "0") == "1"    # chamar o Open-Meteo? Desligado: o servidor só responde com a previsão própria
OM_API_KEY = os.environ.get("OM_API_KEY", "").strip()
OM_BASE = "https://customer-api.open-meteo.com" if OM_API_KEY else "https://api.open-meteo.com"
OM_TTL = int(os.environ.get("OM_TTL_MIN", "360")) * 60
OM_ORCAMENTO_DIA = int(os.environ.get("OM_ORCAMENTO_DIA", "7000"))
OM_IP_POR_HORA = int(os.environ.get("OM_IP_POR_HORA", "60"))
OM_POR_MIN, OM_POR_HORA = 450, 4000          # folga sob os limites gratuitos (600/min, 5.000/h)
OM_STALE_MAX = 24 * 3600                      # resposta velha ainda serve por até 24 h (enquanto atualiza)
OM_PARAMS = {"latitude", "longitude", "hourly", "daily", "current", "timezone", "forecast_days"}
OM_VARS = {
    "wind_speed_10m", "wind_direction_10m", "temperature_2m", "precipitation", "weather_code", "cape", "cloud_cover",
    "precipitation_probability", "pressure_msl", "apparent_temperature", "relative_humidity_2m",
    "temperature_2m_max", "temperature_2m_min", "precipitation_sum", "precipitation_probability_max",
    "sunrise", "sunset", "uv_index_max",
}


def validar_consulta(qs):
    """Aceita só o tipo de pedido que o mapa faz. Devolve (True, (chave, url_open_meteo, peso)) ou (False, motivo)."""
    if len(qs) > 20000:
        return False, "consulta grande demais"
    q = urllib.parse.parse_qs(qs, keep_blank_values=False)
    if not set(q) <= OM_PARAMS:
        return False, "parâmetro não permitido: " + ", ".join(sorted(set(q) - OM_PARAMS))
    if "latitude" not in q or "longitude" not in q:
        return False, "faltam latitude e longitude no endereço"
    if any(len(v) != 1 for v in q.values()):
        return False, "parâmetro repetido"
    try:
        lats = [float(x) for x in q["latitude"][0].split(",")]
        lons = [float(x) for x in q["longitude"][0].split(",")]
    except ValueError:
        return False, "coordenadas inválidas"
    if len(lats) != len(lons) or not 1 <= len(lats) <= 200:
        return False, "número de pontos inválido (1 a 200)"
    if any(not -70 <= a <= 25 for a in lats) or any(not -110 <= o <= 5 for o in lons):
        return False, "fora da área do mapa"
    nvars = 0
    for k in ("hourly", "daily", "current"):
        if k in q:
            nomes = q[k][0].split(",")
            if not nomes or any(n not in OM_VARS for n in nomes):
                return False, "variável não permitida"
            nvars += len(nomes)
    if nvars == 0:
        return False, "nenhuma variável pedida"
    fd = q.get("forecast_days", ["7"])[0]
    if not fd.isdigit() or not 1 <= int(fd) <= 7:
        return False, "forecast_days inválido"
    tz = q.get("timezone", ["UTC"])[0]
    if len(tz) > 40 or not re.fullmatch(r"auto|UTC|[A-Za-z_]+(/[A-Za-z_+\-0-9]+)*", tz):
        return False, "timezone inválido"
    if len(lats) == 1:   # pedido de um ponto só: arredonda (~1 km) para vários cliques próximos usarem a mesma resposta
        q["latitude"], q["longitude"] = ["%.2f" % lats[0]], ["%.2f" % lons[0]]
    itens = sorted((k, v[0]) for k, v in q.items())
    canon = urllib.parse.urlencode(itens, safe=",/", quote_via=urllib.parse.quote)
    peso = len(lats) * max(1, math.ceil(nvars / 10))
    url = OM_BASE + "/v1/forecast?" + canon + ("&apikey=" + urllib.parse.quote(OM_API_KEY) if OM_API_KEY else "")
    info = {
        "lats": [float(x) for x in q["latitude"][0].split(",")], "lons": [float(x) for x in q["longitude"][0].split(",")],
        "hourly": q["hourly"][0].split(",") if "hourly" in q else [], "daily": "daily" in q, "current": "current" in q,
        "daily_vars": q["daily"][0].split(",") if "daily" in q else [], "current_vars": q["current"][0].split(",") if "current" in q else [],
        "forecast_days": int(fd), "tz": tz,
    }
    return True, (canon, url, peso, info)


class CacheOpenMeteo:
    def __init__(self, ttl=OM_TTL):
        self.ttl = ttl
        self.lock = threading.Lock()
        self.itens, self.emvoo = {}, {}
        self.dia, self.gasto_dia = None, 0
        self.jan_min, self.jan_h, self.por_ip = deque(), deque(), {}
        self.upstream = self._upstream_real
        self.dormir = time.sleep
        self.stats = {"hit": 0, "stale": 0, "miss": 0, "chamadas": 0}
        self.ultimo_erro = ""
        self.pausa_ate = 0.0

    @staticmethod
    def _upstream_real(url):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "chuvento-cache/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            try:
                detalhe = e.read()[:200]
            except Exception:
                detalhe = b""
            return e.code, detalhe
        except Exception as e:
            return 0, ("%s: %s" % (type(e).__name__, e)).encode("utf-8", "replace")[:200]

    def _orcamento_ok(self, peso):          # chamar com self.lock
        hoje = datetime.now(UTC).date()
        if self.dia != hoje:
            self.dia, self.gasto_dia = hoje, 0
        limite = time.time() - 3600
        while self.jan_h and self.jan_h[0][0] < limite:
            self.jan_h.popleft()
        return self.gasto_dia + peso <= OM_ORCAMENTO_DIA and sum(w for _, w in self.jan_h) + peso <= OM_POR_HORA

    def _ip_ok(self, ip):                   # chamar com self.lock
        d, agora = self.por_ip.setdefault(ip, deque()), time.time()
        while d and d[0] < agora - 3600:
            d.popleft()
        if len(d) >= OM_IP_POR_HORA:
            return False
        d.append(agora)
        if len(self.por_ip) > 5000:
            self.por_ip = {k: v for k, v in self.por_ip.items() if v and v[-1] > agora - 3600}
        return True

    def _ritmo(self, peso):
        """Espera até caber no limite por minuto e registra o gasto."""
        while True:
            with self.lock:
                agora = time.time()
                while self.jan_min and self.jan_min[0][0] < agora - 60:
                    self.jan_min.popleft()
                if not self.jan_min or sum(w for _, w in self.jan_min) + peso <= OM_POR_MIN:
                    self.jan_min.append((agora, peso))
                    self.jan_h.append((agora, peso))
                    self.gasto_dia += peso
                    self.stats["chamadas"] += peso
                    return
                espera = self.jan_min[0][0] + 60 - agora
            self.dormir(min(max(espera, .2), 5))

    def _buscar(self, chave, url, peso, ev):
        try:
            self._ritmo(peso)
            st, corpo = self.upstream(url)
            for espera in (4, 12):   # recusa (429), falha de rede ou erro 5xx: tenta de novo com espera
                if st == 200 or st in (400, 401, 403, 404) or (st == 429 and b"Daily" in corpo):
                    break           # erro que não adianta repetir (a cota do dia acabou: só volta amanhã)
                self.dormir(espera)
                st, corpo = self.upstream(url)
            if st == 200 and corpo[:1] in (b"{", b"["):
                self.pausa_ate = 0.0
                item = {"t": time.time(), "json": corpo, "gz": gzip.compress(corpo, 5)}
                with self.lock:
                    self.itens[chave] = item
                    if len(self.itens) > 600:
                        for k in sorted(self.itens, key=lambda k: self.itens[k]["t"])[:60]:
                            self.itens.pop(k, None)
            else:
                diaria = st == 429 and b"Daily" in corpo
                self.pausa_ate = time.time() + (1800 if diaria else 60)   # não insiste: os visitantes vão direto ao Open-Meteo nesse intervalo
                self.ultimo_erro = "Open-Meteo respondeu %s %s" % (st or "(sem resposta)", corpo.decode("utf-8", "replace")[:150])
                log("aviso: %s · pedido de %d pontos" % (self.ultimo_erro, peso))
        finally:
            with self.lock:
                self.emvoo.pop(chave, None)
            ev.set()

    @staticmethod
    def _ok(it, estado):
        return {"status": 200, "json": it["json"], "gz": it["gz"], "cache": estado}

    @staticmethod
    def _erro(codigo, msg, estado="ERRO"):
        return {"status": codigo, "corpo": json.dumps({"erro": msg}).encode("utf-8"), "cache": estado}

    def atende(self, qs, ip):
        ok, res = validar_consulta(qs)
        if not ok:
            return self._erro(400, res)
        chave, url, peso, info = res
        if PROPRIA is not None:             # 1º: tenta responder com a previsão própria (sem gastar nenhuma chamada)
            try:
                if PROPRIA.pode(info):
                    corpo, gz = PROPRIA.responder(info)
                    return {"status": 200, "json": corpo, "gz": gz, "cache": "OWN"}
                if PROPRIA.capaz(info):      # ela sabe responder, mas ainda está carregando (ex.: logo após um reinício)
                    return self._erro(503, "previsão própria carregando; tente em instantes", "CARREGANDO")   # não gasta a cota do Open-Meteo à toa
            except Exception as e:
                log("aviso: previsão própria falhou, usando o Open-Meteo (%s: %s)" % (type(e).__name__, e))
        if PROPRIA is not None and not OM_UPSTREAM:   # independente do Open-Meteo: o que a previsão própria não responde não é atendido
            return self._erro(501, "pedido não atendido pela previsão própria")
        agora, dono, ev = time.time(), False, None
        with self.lock:
            it = self.itens.get(chave)
            if it and agora - it["t"] < self.ttl:
                self.stats["hit"] += 1
                return self._ok(it, "HIT")
            if it and agora - it["t"] > OM_STALE_MAX:
                it = None
            ev = self.emvoo.get(chave)
            pausado = time.time() < self.pausa_ate
            if ev is None and not pausado and self._orcamento_ok(peso) and (it is not None or self._ip_ok(ip)):
                ev = self.emvoo[chave] = threading.Event()
                dono = True
        if it is not None:                  # resposta velha: entrega já e atualiza em segundo plano
            self.stats["stale"] += 1
            if dono:
                threading.Thread(target=self._buscar, args=(chave, url, peso, ev), daemon=True).start()
            return self._ok(it, "STALE")
        if dono:
            self.stats["miss"] += 1
            self._buscar(chave, url, peso, ev)
        elif ev is not None:
            ev.wait(120)                    # outro visitante já está buscando a mesma coisa
        elif pausado:
            return self._erro(503, "Open-Meteo recusou o pedido; o servidor espera um pouco antes de tentar de novo (" + self.ultimo_erro + ")")
        else:
            return self._erro(429, "limite de consultas atingido; tente de novo em alguns minutos")
        with self.lock:
            it = self.itens.get(chave)
        return self._ok(it, "MISS") if it else self._erro(502, "Open-Meteo indisponível no momento" + (" (" + self.ultimo_erro + ")" if self.ultimo_erro else ""))


CACHE_OM = CacheOpenMeteo()


# ---------------------------------------------------------------- servidor (CORS + gzip)
class Servidor(BaseHTTPRequestHandler):
    def _responde(self, codigo, corpo, tipo="application/json", gz=False, so_cabecalho=False, extra=None, cache="public, max-age=10"):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", cache)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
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
        if caminho == "/v1/forecast":
            if so_cabecalho:
                return self._responde(200, b"", so_cabecalho=True)
            ip = self.headers.get("X-Forwarded-For", "").split(",")[0].strip() or self.client_address[0]
            r = CACHE_OM.atende(self.path.partition("?")[2], ip)
            extra = {"X-Cache": r["cache"]}
            if r["status"] != 200:
                if r["status"] == 429:
                    extra["Retry-After"] = "60"
                return self._responde(r["status"], r["corpo"], extra=extra, cache="no-store")
            if "gzip" in self.headers.get("Accept-Encoding", ""):
                return self._responde(200, r["gz"], gz=True, extra=extra, cache="public, max-age=300")
            return self._responde(200, r["json"], extra=extra, cache="public, max-age=300")
        if caminho == "/busca":
            if so_cabecalho:
                return self._responde(200, b"", so_cabecalho=True)
            if BUSCA is None or not BUSCA.INDICE["pronto"]:
                return self._responde(503, b'{"carregando":true}', cache="no-store")
            q = urllib.parse.parse_qs(self.path.partition("?")[2]).get("q", [""])[0][:60]
            corpo = json.dumps({"results": BUSCA.buscar(q)}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            return self._responde(200, corpo, cache="public, max-age=3600")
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
    if BUSCA is not None and not a.uma_vez and not a.sem_servidor:
        BUSCA.iniciar(log)
    if PROPRIA is not None and not a.uma_vez and not a.sem_servidor:
        PROPRIA.iniciar()
        log("previsão própria (GFS/NOAA) ligada: o 1º download leva alguns minutos")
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
