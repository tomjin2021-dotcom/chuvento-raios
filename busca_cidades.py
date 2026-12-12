#!/usr/bin/env python3
"""
busca_cidades.py  ·  busca de cidades do Brasil, sem depender do Open-Meteo

Ao iniciar, o servidor baixa do GeoNames (licença CC BY 4.0) a lista de lugares do Brasil
(BR.zip) e os nomes dos estados (admin1CodesASCII.txt), guarda só as cidades e povoados na memória
e responde a /busca?q=... no mesmo formato do geocoder do Open-Meteo, que o mapa já entende.

Atribuição exigida (CC BY 4.0): "Cidades: GeoNames (geonames.org), CC BY 4.0".

Variável de ambiente (opcional):
    BUSCA_PROPRIA=0     desliga e volta a usar o geocoder do Open-Meteo
"""
import io
import os
import threading
import time
import unicodedata
import urllib.request
import zipfile

URL_BR = "https://download.geonames.org/export/dump/BR.zip"
URL_ADMIN1 = "https://download.geonames.org/export/dump/admin1CodesASCII.txt"
IGNORAR = {"PPLX", "PPLH", "PPLQ", "PPLW", "PPLCH"}      # bairros/seções e lugares históricos, abandonados ou destruídos
INDICE = {"pronto": False, "lugares": []}


def norm(texto):
    """Minúsculas, sem acentos, hífens como espaço."""
    t = unicodedata.normalize("NFKD", texto or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower().replace("-", " ").replace("'", " ")
    return " ".join(t.split())


def parse(zip_bytes, admin1_texto):
    """Lê o BR.zip do GeoNames (colunas separadas por tabulação) e devolve a lista de lugares."""
    estados = {}
    for linha in admin1_texto.splitlines():
        p = linha.split("\t")
        if len(p) >= 2:
            estados[p[0]] = p[1]
    melhor = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        nome = "BR.txt" if "BR.txt" in z.namelist() else [n for n in z.namelist() if n.lower().endswith(".txt") and "readme" not in n.lower()][0]
        with z.open(nome) as f:
            for bruto in f:
                c = bruto.decode("utf-8", "replace").rstrip("\n").split("\t")
                if len(c) < 15 or c[6] != "P" or c[7] in IGNORAR or not c[7].startswith("PPL"):
                    continue
                try:
                    lat, lon, pop = float(c[4]), float(c[5]), int(c[14] or 0)
                except ValueError:
                    continue
                chave = (norm(c[1]), c[10])
                atual = melhor.get(chave)
                if atual is None or pop > atual[5]:
                    melhor[chave] = (chave[0], c[1], estados.get("BR." + c[10], ""), lat, lon, pop)
    return list(melhor.values())


def buscar(q, limite=6):
    nq = norm(q)
    if len(nq) < 2 or not INDICE["pronto"]:
        return []
    achados = []
    for nome_norm, nome, estado, lat, lon, pop in INDICE["lugares"]:
        if nome_norm == nq:
            nivel = 0
        elif nome_norm.startswith(nq):
            nivel = 1
        elif any(p.startswith(nq) for p in nome_norm.split()):
            nivel = 2
        else:
            continue
        achados.append((nivel, -pop, nome, estado, lat, lon))
    achados.sort(key=lambda x: (x[0], x[1], len(x[2])))
    return [{"name": n, "latitude": la, "longitude": lo, "admin1": est, "admin2": "", "country_code": "BR"} for _, _, n, est, la, lo in achados[:limite]]


def _baixar(url):
    req = urllib.request.Request(url, headers={"User-Agent": "chuvento-busca/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def carregar(baixar=_baixar):
    zip_bytes = baixar(URL_BR)
    try:
        admin1 = baixar(URL_ADMIN1).decode("utf-8", "replace")
    except Exception:
        admin1 = ""                                  # sem os nomes dos estados a busca continua, só sem o estado ao lado
    lugares = parse(zip_bytes, admin1)
    INDICE["lugares"], INDICE["pronto"] = lugares, True
    return len(lugares)


def iniciar(log=print):
    if os.environ.get("BUSCA_PROPRIA", "1") == "0":
        return None

    def corre():
        while not INDICE["pronto"]:
            try:
                n = carregar()
                log("busca de cidades pronta: %d lugares do Brasil (GeoNames)" % n)
            except Exception as e:
                log("aviso: falha ao carregar a busca de cidades (%s: %s); nova tentativa em 10 min" % (type(e).__name__, e))
                time.sleep(600)

    t = threading.Thread(target=corre, daemon=True)
    t.start()
    return t
