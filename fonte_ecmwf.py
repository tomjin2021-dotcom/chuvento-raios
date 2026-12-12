#!/usr/bin/env python3
"""
fonte_ecmwf.py  ·  FASE 3: modelo do ECMWF (IFS, dados abertos) para a previsão própria do Chuvento

Baixa do ECMWF (licença CC-BY-4.0, uso comercial permitido com atribuição) só os campos que o mapa usa,
para a América do Sul, em passos de 3 h. Usa o índice (.index) de cada arquivo para baixar só as
mensagens necessárias (poucos MB por horário). Devolve o MESMO formato do gfs_modelo.montar(), então o
previsao_propria.py usa as duas fontes sem diferença.

Campos (nomes do ECMWF): 10u, 10v (vento), 2t (temperatura), tp (chuva acumulada), tcc (nuvens, 0-1),
                         mucape (CAPE), msl (pressão ao nível do mar).

Teste no seu PC (precisa de:  pip install eccodes numpy):
    python fonte_ecmwf.py --teste

Atribuição exigida (CC-BY-4.0): "Contém dados do ECMWF (IFS) © ECMWF, licença CC BY 4.0, modificados".
Confira o texto exato nos termos: https://apps.ecmwf.int/datasets/licences/general/
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import gfs_modelo as gfs

UTC = timezone.utc
RAIZES = ["https://data.ecmwf.int/forecasts", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"]
# nome ECMWF -> nome interno (os mesmos do gfs_modelo.CAMPOS)
PARAMS = {"10u": "u10", "10v": "v10", "2t": "t2m", "2d": "d2m", "tp": "tp", "tcc": "tcc", "mucape": "cape", "msl": "msl"}
# fonte "estendida": só o necessário para os dias 4 a 8 (temperatura, chuva, nuvens, CAPE), de 6 em 6 h, ciclos 00 e 12 UTC
PARAMS_EXT = {"2t": "t2m", "tp": "tp", "tcc": "tcc", "mucape": "cape"}
PASSOS_EXT = [84] + list(range(90, 193, 6))       # o 84 é só a âncora para calcular a chuva do primeiro período


def base_url(raiz, ciclo, passo):
    return "%s/%s/%02dz/ifs/0p25/oper/%s0000-%dh-oper-fc" % (raiz, ciclo.strftime("%Y%m%d"), ciclo.hour, ciclo.strftime("%Y%m%d%H"), passo)


def existe(url):
    try:
        gfs.http(url, intervalo=(0, 0), tentativas=1, timeout=25)
        return True
    except Exception:
        return False


def achar_ciclo(ultimo_passo):
    """Ciclo mais recente (00/06/12/18 UTC) que já tem o último horário pedido publicado."""
    t = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    t = t.replace(hour=t.hour - t.hour % 6)
    for _ in range(8):
        for raiz in RAIZES:
            if existe(base_url(raiz, t, ultimo_passo) + ".index"):
                return t
        t -= timedelta(hours=6)
    raise RuntimeError("não achei nenhum ciclo recente do ECMWF")


def ler_indice(texto):
    """Cada linha é um JSON com param, levtype, _offset e _length (faixa de bytes da mensagem)."""
    itens = []
    for linha in texto.splitlines():
        linha = linha.strip()
        if not linha:
            continue
        try:
            r = json.loads(linha)
        except ValueError:
            continue
        if "_offset" in r and "_length" in r:
            itens.append(r)
    return itens


def escolher(itens, param):
    """Mensagem de superfície do parâmetro (sem nível de pressão)."""
    for r in itens:
        if r.get("param") == param and r.get("levtype", "sfc") == "sfc" and "levelist" not in r:
            return r
    return None


def baixar_passo(ciclo, passo, params=None):
    """Devolve (passo, {nome_interno: bytes ou None}) tentando cada servidor na ordem."""
    params = params or PARAMS
    ultimo = None
    for raiz in RAIZES:
        try:
            url = base_url(raiz, ciclo, passo)
            itens = ler_indice(gfs.http(url + ".index").decode("utf-8", "replace"))
            saida = {}
            for param, nome in params.items():
                r = escolher(itens, param)
                if r is None:
                    saida[nome] = None
                    continue
                ini = int(r["_offset"])
                saida[nome] = gfs.http(url + ".grib2", intervalo=(ini, ini + int(r["_length"]) - 1))
            return passo, saida
        except Exception as e:
            ultimo = e
    raise ultimo


def converter(nome, a):
    if nome in ("t2m", "d2m"):
        return a - 273.15        # K -> °C
    if nome == "tcc":
        return a * 100.0         # fração (0-1) -> %
    if nome == "msl":
        return a / 100.0         # Pa -> hPa
    return a                      # u10, v10 (m/s), cape (J/kg), tp (m, acumulado)


def montar(ciclo, passos, lote=4, params=None):
    """Mesmo formato do gfs_modelo.montar(): dict com ciclo, tempos, lat, lon e os campos (T, lat, lon) em float16."""
    import numpy as np
    params = params or PARAMS
    gfs.log("ECMWF · ciclo %s · baixando %d horários…" % (ciclo.strftime("%d/%m %Hz"), len(passos)))
    t0, mb = time.time(), 0.0
    lats = lons = None
    pilha = {n: [] for n in params.values()}
    for ini in range(0, len(passos), lote):
        sub = passos[ini:ini + lote]
        with ThreadPoolExecutor(max_workers=lote) as ex:
            resultados = list(ex.map(lambda p: baixar_passo(ciclo, p, params), sub))
        for passo, campos in resultados:
            for nome in params.values():
                dados = campos[nome]
                if dados is None:
                    pilha[nome].append(None)
                    continue
                mb += len(dados) / 1e6
                la, lo, m = gfs.decodificar(dados)
                lats, lons = la, lo
                m = converter(nome, m)
                pilha[nome].append(m if nome == "tp" else m.astype("float16"))   # a chuva acumulada fica em float32 até a diferença
        del resultados
    gfs.log("ECMWF · download e leitura concluídos: %.0f MB em %.0f s" % (mb, time.time() - t0))
    forma = (len(lats), len(lons))
    saida = {}
    for nome, lista in pilha.items():
        if nome == "tp":
            continue
        saida[nome] = np.stack([x if x is not None else np.full(forma, np.nan, "float16") for x in lista])
    # chuva: o ECMWF dá o total acumulado desde o início da previsão; a taxa de cada período = diferença / horas (m -> mm)
    tp = np.stack([x if x is not None else np.full(forma, np.nan, "float32") for x in pilha["tp"]]).astype("float32")
    if passos[0] == 0:
        tp[0] = np.where(np.isnan(tp[0]), 0.0, tp[0])      # no horário 0 o acumulado é zero
    taxa = np.zeros_like(tp)
    for i in range(1, len(passos)):
        taxa[i] = np.maximum(tp[i] - tp[i - 1], 0) * 1000.0 / (passos[i] - passos[i - 1])
    if len(passos) > 1:
        taxa[0] = taxa[1]
    saida["prate"] = taxa.astype("float16")
    if passos[0] == 0 and len(passos) > 1:                  # campo que só existe a partir do horário 3 (ex.: CAPE): usa o do horário seguinte
        for nome in saida:
            if np.isnan(saida[nome][0]).all():
                saida[nome][0] = saida[nome][1]
    tempos = np.array([int((ciclo + timedelta(hours=p)).timestamp()) for p in passos], dtype="int64")
    return {"ciclo": int(ciclo.timestamp()), "tempos": tempos, "lat": lats, "lon": lons, **saida}


def achar_ciclo_ext(ultimo_passo):
    """Ciclo 00 ou 12 UTC mais recente que já tem o passo pedido (passos acima de 144 h só existem nesses ciclos)."""
    t = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    t = t.replace(hour=12 if t.hour >= 12 else 0)
    for _ in range(6):
        for raiz in RAIZES:
            if existe(base_url(raiz, t, ultimo_passo) + ".index"):
                return t
        t -= timedelta(hours=12)
    raise RuntimeError("não achei nenhum ciclo 00/12 recente do ECMWF com passos longos")


def montar_estendido(ciclo, passos=None):
    """Só temperatura, chuva, nuvens e CAPE, de 6 em 6 h até ~8 dias. Descarta o 1º passo (âncora da chuva)."""
    passos = passos or PASSOS_EXT
    d = montar(ciclo, passos, lote=3, params=PARAMS_EXT)
    for k, v in list(d.items()):
        if k in ("ciclo", "lat", "lon"):
            continue
        d[k] = v[1:]
    return d


def main():
    ap = argparse.ArgumentParser(description="Fase 3: baixa o ECMWF IFS (dados abertos) para a América do Sul")
    ap.add_argument("--horas", type=int, default=84)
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
    gfs.log("grade %d × %d pontos, %d horários" % (len(dados["lat"]), len(dados["lon"]), len(passos)))
    if a.teste:
        gfs.mostrar(dados, [("São Paulo", -23.55, -46.63), ("Manaus", -3.12, -60.02), ("Porto Alegre", -30.03, -51.23)])


if __name__ == "__main__":
    main()
