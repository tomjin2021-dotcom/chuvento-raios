#!/usr/bin/env python3
"""
gfs_modelo.py  ·  FASE 1 da fonte própria de previsão do Chuvento

Baixa do modelo GFS (NOAA, dados públicos) só os campos que o mapa usa, só para a América do Sul,
e salva tudo num arquivo pequeno (gfs_sa.npz). Em vez de baixar arquivos de ~500 MB, usa o índice (.idx)
de cada arquivo e baixa só as ~7 mensagens necessárias (poucos MB por horário).

Campos: vento a 10 m (U e V), temperatura a 2 m, taxa de chuva, nuvens (cobertura total),
        CAPE (energia para tempestades) e pressão ao nível do mar.

Instalação (uma vez):
    pip install eccodes numpy

Uso:
    python gfs_modelo.py --teste        # baixa o ciclo mais recente e mostra a previsão para algumas cidades
    python gfs_modelo.py --horas 48     # prevê até 48 h (padrão: 72 h, de 3 em 3 h)

Fonte dos dados: NOAA/NCEP Global Forecast System (GFS), via AWS Open Data. Cite: "Modelo: GFS, NOAA/NCEP".
"""
import argparse
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

UTC = timezone.utc
BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
# América do Sul (longitude em 0-360, como o GFS usa)
LAT_N, LAT_S, LON_W, LON_E = 25.0, -70.0, 250.0, 355.0
# nome interno -> (variável, nível) como aparecem no arquivo .idx
CAMPOS = {
    "u10": ("UGRD", "10 m above ground"),
    "v10": ("VGRD", "10 m above ground"),
    "t2m": ("TMP", "2 m above ground"),
    "d2m": ("DPT", "2 m above ground"),
    "prate": ("PRATE", "surface"),
    "tcc": ("TCDC", "entire atmosphere"),
    "cape": ("CAPE", "surface"),
    "msl": ("PRMSL", "mean sea level"),
}


def log(msg):
    print(datetime.now(UTC).strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- rede
def http(url, metodo="GET", intervalo=None, tentativas=3, timeout=90):
    ultimo = None
    for i in range(tentativas):
        try:
            req = urllib.request.Request(url, method=metodo, headers={"User-Agent": "chuvento-gfs/1.0"})
            if intervalo:
                req.add_header("Range", "bytes=%d-%s" % (intervalo[0], "" if intervalo[1] is None else intervalo[1]))
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read() if metodo == "GET" else b""
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            ultimo = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            ultimo = e
        time.sleep(1.5 * (i + 1))
    raise ultimo


def url_grib(ciclo, passo):
    return "%s/gfs.%s/%02d/atmos/gfs.t%02dz.pgrb2.0p25.f%03d" % (BASE, ciclo.strftime("%Y%m%d"), ciclo.hour, ciclo.hour, passo)


def existe(url):
    try:
        http(url, "HEAD", tentativas=1, timeout=20)
        return True
    except Exception:
        return False


def achar_ciclo(ultimo_passo):
    """Ciclo (00/06/12/18 UTC) mais recente que já tem o último horário pedido publicado."""
    t = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    t = t.replace(hour=t.hour - t.hour % 6)
    for _ in range(8):
        if existe(url_grib(t, ultimo_passo) + ".idx"):
            return t
        t -= timedelta(hours=6)
    raise RuntimeError("não achei nenhum ciclo recente do GFS")


# ---------------------------------------------------------------- índice (.idx) e escolha das mensagens
def ler_indice(texto):
    """Linhas 'num:offset:d=AAAAMMDDHH:VAR:NÍVEL:PRAZO:' -> lista de dicts, com o byte inicial de cada mensagem."""
    itens = []
    for linha in texto.splitlines():
        p = linha.split(":")
        if len(p) >= 6 and p[1].isdigit():
            itens.append({"off": int(p[1]), "var": p[3], "nivel": p[4], "prazo": p[5]})
    return itens


def escolher(itens, var, nivel):
    """Entre as mensagens da mesma variável/nível, prefere o valor instantâneo; senão a média mais recente."""
    cand = [(i, it) for i, it in enumerate(itens) if it["var"] == var and it["nivel"] == nivel]
    if not cand:
        return None
    for i, it in cand:
        if it["prazo"] == "anl" or re.fullmatch(r"\d+ hour fcst", it["prazo"]):
            return i
    def inicio(c):
        m = re.match(r"(\d+)-(\d+) hour (ave|acc)", c[1]["prazo"])
        return int(m.group(1)) if m else -1
    return max(cand, key=inicio)[0]


def faixa(itens, i):
    fim = itens[i + 1]["off"] - 1 if i + 1 < len(itens) else None
    return itens[i]["off"], fim


def baixar_passo(ciclo, passo):
    """Baixa, para um horário de previsão, só as mensagens dos CAMPOS. Devolve {nome: bytes ou None}."""
    url = url_grib(ciclo, passo)
    itens = ler_indice(http(url + ".idx").decode("utf-8", "replace"))
    saida = {}
    for nome, (var, nivel) in CAMPOS.items():
        i = escolher(itens, var, nivel)
        saida[nome] = http(url, intervalo=faixa(itens, i)) if i is not None else None
    return passo, saida


# ---------------------------------------------------------------- decodificação (GRIB2)
def decodificar(dados):
    """Uma mensagem GRIB2 -> (lats, lons, matriz) já recortada na América do Sul (lat decrescente, lon -180..180 crescente)."""
    import numpy as np
    from eccodes import codes_get, codes_get_values, codes_new_from_message, codes_release, codes_set

    gid = codes_new_from_message(dados)
    try:
        codes_set(gid, "missingValue", 1e20)
        ni, nj = codes_get(gid, "Ni"), codes_get(gid, "Nj")
        lat1, lon1 = codes_get(gid, "latitudeOfFirstGridPointInDegrees"), codes_get(gid, "longitudeOfFirstGridPointInDegrees")
        di, dj = codes_get(gid, "iDirectionIncrementInDegrees"), codes_get(gid, "jDirectionIncrementInDegrees")
        jpos = codes_get(gid, "jScansPositively")
        v = codes_get_values(gid).reshape(nj, ni).astype("float32")
    finally:
        codes_release(gid)
    v[v >= 1e19] = np.nan
    lats = lat1 + (np.arange(nj) * dj if jpos else -np.arange(nj) * dj)
    lons = (lon1 + np.arange(ni) * di) % 360
    return recortar(lats, lons, v)


def recortar(lats, lons, v):
    import numpy as np
    il = np.where((lats <= LAT_N) & (lats >= LAT_S))[0]
    ic = np.where((lons >= LON_W) & (lons <= LON_E))[0]
    il = il[np.argsort(-lats[il])]
    ic = ic[np.argsort(lons[ic])]
    return lats[il], lons[ic] - 360.0, v[np.ix_(il, ic)]


def converter(nome, a):
    if nome in ("t2m", "d2m"):
        return a - 273.15              # K -> °C
    if nome == "prate":
        return a * 3600.0              # kg/m²/s -> mm/h
    if nome == "msl":
        return a / 100.0               # Pa -> hPa
    return a


# ---------------------------------------------------------------- montagem
def montar(ciclo, passos, lote=4):
    """Baixa e decodifica em lotes pequenos (para usar pouca memória). Devolve os campos em float16."""
    import numpy as np
    log("ciclo %s · baixando %d horários (só os campos necessários)…" % (ciclo.strftime("%d/%m %Hz"), len(passos)))
    t0, mb = time.time(), 0.0
    lats = lons = None
    pilha = {n: [] for n in CAMPOS}
    for ini in range(0, len(passos), lote):
        sub = passos[ini:ini + lote]
        with ThreadPoolExecutor(max_workers=lote) as ex:
            resultados = list(ex.map(lambda p: baixar_passo(ciclo, p), sub))
        for passo, campos in resultados:
            for nome in CAMPOS:
                dados = campos[nome]
                if dados is None:
                    pilha[nome].append(None)
                    continue
                mb += len(dados) / 1e6
                la, lo, m = decodificar(dados)
                lats, lons = la, lo
                pilha[nome].append(converter(nome, m).astype("float16"))
        del resultados
    log("download e leitura concluídos: %.0f MB em %.0f s" % (mb, time.time() - t0))
    forma = (len(lats), len(lons))
    saida = {}
    for nome, lista in pilha.items():
        saida[nome] = np.stack([x if x is not None else np.full(forma, np.nan, "float16") for x in lista])
    # a chuva não existe no horário 0: usa a do horário seguinte
    if len(passos) > 1 and passos[0] == 0:
        saida["prate"][0] = saida["prate"][1]
    tempos = np.array([int((ciclo + timedelta(hours=p)).timestamp()) for p in passos], dtype="int64")
    return {"ciclo": int(ciclo.timestamp()), "tempos": tempos, "lat": lats, "lon": lons, **saida}


def amostra(dados, nome, lat, lon):
    """Interpolação bilinear de um campo (T, lat, lon) num ponto; devolve a série no tempo."""
    import numpy as np
    la, lo = dados["lat"], dados["lon"]
    i = np.interp(lat, la[::-1], np.arange(len(la))[::-1])
    j = np.interp(lon, lo, np.arange(len(lo)))
    i0, j0 = int(np.floor(i)), int(np.floor(j))
    i1, j1 = min(i0 + 1, len(la) - 1), min(j0 + 1, len(lo) - 1)
    fi, fj = i - i0, j - j0
    c = dados[nome]
    f = lambda a, b: c[:, a, b].astype("float64")
    return f(i0, j0) * (1 - fi) * (1 - fj) + f(i0, j1) * (1 - fi) * fj + f(i1, j0) * fi * (1 - fj) + f(i1, j1) * fi * fj


def mostrar(dados, cidades):
    import numpy as np
    for nome, lat, lon in cidades:
        u, v = amostra(dados, "u10", lat, lon), amostra(dados, "v10", lat, lon)
        vel, dire = np.hypot(u, v) * 3.6, (270 - np.degrees(np.arctan2(v, u))) % 360
        t, p, c, k, m = (amostra(dados, x, lat, lon) for x in ("t2m", "prate", "tcc", "cape", "msl"))
        print("\n== %s (%.2f, %.2f) ==" % (nome, lat, lon))
        print("hora local | temp °C | vento km/h (dir) | chuva mm/h | nuvens %  | CAPE J/kg | pressão hPa")
        for n, ts in enumerate(dados["tempos"]):
            h = datetime.fromtimestamp(int(ts) - 3 * 3600, UTC).strftime("%d/%m %Hh")
            print("%10s | %7.1f | %8.0f (%3.0f°)   | %9.2f  | %8.0f  | %9.0f | %10.1f" % (h, t[n], vel[n], dire[n], p[n], c[n], k[n], m[n]))


def main():
    ap = argparse.ArgumentParser(description="Fase 1: baixa o GFS (NOAA) para a América do Sul")
    ap.add_argument("--horas", type=int, default=72, help="até quantas horas à frente (padrão 72, de 3 em 3 h)")
    ap.add_argument("--saida", default="gfs_sa.npz")
    ap.add_argument("--teste", action="store_true", help="mostra a previsão de algumas cidades para você conferir")
    a = ap.parse_args()
    try:
        import numpy as np
        import eccodes  # noqa: F401
    except ImportError:
        sys.exit("Faltam as bibliotecas. Rode:  pip install eccodes numpy")
    passos = list(range(0, a.horas + 1, 3))
    ciclo = achar_ciclo(passos[-1])
    dados = montar(ciclo, passos)
    np.savez_compressed(a.saida, **dados)
    log("salvo em %s (grade %d × %d pontos, %d horários)" % (a.saida, len(dados["lat"]), len(dados["lon"]), len(passos)))
    if a.teste:
        mostrar(dados, [("São Paulo", -23.55, -46.63), ("Manaus", -3.12, -60.02), ("Porto Alegre", -30.03, -51.23)])


if __name__ == "__main__":
    main()
