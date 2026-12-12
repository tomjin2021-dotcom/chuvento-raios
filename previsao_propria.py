#!/usr/bin/env python3
"""
previsao_propria.py  ·  FASE 2 da fonte própria de previsão do Chuvento

Guarda em memória o modelo GFS (NOAA) para a América do Sul, atualizado sozinho a cada novo ciclo
(00/06/12/18 UTC), e responde pedidos no MESMO FORMATO do Open-Meteo (/v1/forecast). Assim o mapa
continua igual, mas a previsão passa a vir daqui, sem limite de chamadas.

É usado pelo glm_raios.py: se este arquivo (e o gfs_modelo.py) estiverem na mesma pasta e as
bibliotecas  eccodes numpy tzdata  estiverem instaladas, os pedidos que ele sabe responder saem
daqui; todo o resto continua indo ao Open-Meteo, como antes.

Variáveis de ambiente (opcionais):
    PREVISAO_PROPRIA=0     desliga e volta a usar só o Open-Meteo
    GFS_RETER_H=18         horas de passado guardadas (para cobrir desde a meia-noite local)
"""
import gzip
import json
import math
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np

import gfs_modelo as gfs

try:                                       # ECMWF (dados abertos): melhor modelo; o GFS fica como reserva e para chegar mais cedo
    import fonte_ecmwf as ecmwf
except Exception as _e:
    ecmwf = None
    print("fonte ECMWF desligada (%s: %s)" % (type(_e).__name__, _e), flush=True)

UTC = timezone.utc
HORAS = 84                                   # até quantas horas à frente (cobre 3 dias locais mesmo com o ciclo de ontem)
RETER_S = int(os.environ.get("GFS_RETER_H", "18")) * 3600
VARS_PROPRIAS = {"wind_speed_10m", "wind_direction_10m", "temperature_2m", "precipitation", "weather_code", "cape", "cloud_cover", "pressure_msl", "precipitation_probability"}
UNIDADES = {"time": "iso8601", "wind_speed_10m": "km/h", "wind_direction_10m": "°", "temperature_2m": "°C", "precipitation": "mm",
            "weather_code": "wmo code", "cape": "J/kg", "cloud_cover": "%", "pressure_msl": "hPa", "precipitation_probability": "%"}


def _fuso(nome):
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("America/Sao_Paulo" if nome == "auto" else nome)
    except Exception:
        return timezone(timedelta(hours=0 if nome in ("UTC", "GMT") else -3))


class Armazem:
    def __init__(self):
        self.lock = threading.Lock()
        self.lat = self.lon = None
        self.campos = {n: {} for n in gfs.CAMPOS}      # nome -> {época_s: matriz float16}
        self.origem = {}                                # época_s -> (ciclo, prioridade da fonte, nome da fonte)
        self.ciclos = {}                                # nome da fonte -> último ciclo incorporado
        self.atualizado = 0

    def pronto(self):
        return self.lat is not None and len(self.campos["t2m"]) >= 4

    def incorporar(self, d, fonte="gfs", prioridade=1):
        """Cada horário fica com o dado do ciclo mais recente; no mesmo ciclo, a fonte de maior prioridade (ECMWF) vence.
        Os horários antigos ficam guardados para cobrir desde a meia-noite local."""
        with self.lock:
            self.lat, self.lon = d["lat"], d["lon"]
            ciclo = int(d["ciclo"])
            for i, ts in enumerate(d["tempos"]):
                ts = int(ts)
                antigo = self.origem.get(ts)
                if antigo is not None and (ciclo, prioridade) <= (antigo[0], antigo[1]):
                    continue                             # já tenho algo igual ou melhor para esse horário
                for nome in gfs.CAMPOS:
                    if nome == "prate" and i == 0 and ts in self.campos[nome]:
                        continue                         # a chuva do horário 0 é só uma cópia: mantém a que já existe
                    self.campos[nome][ts] = np.array(d[nome][i])
                self.origem[ts] = (ciclo, prioridade, fonte)
            limite = time.time() - RETER_S
            for ts in [t for t in self.origem if t < limite]:
                self.origem.pop(ts, None)
                for nome in gfs.CAMPOS:
                    self.campos[nome].pop(ts, None)
            self.ciclos[fonte] = ciclo
            self.atualizado = time.time()

    def resumo(self):
        with self.lock:
            fontes = {}
            for _, (_, _, f) in self.origem.items():
                fontes[f] = fontes.get(f, 0) + 1
            return fontes

    def cobre(self, lats, lons):
        la, lo = self.lat, self.lon
        return bool(la is not None and min(lats) >= la[-1] and max(lats) <= la[0] and min(lons) >= lo[0] and max(lons) <= lo[-1])


ARMAZEM = Armazem()


def pode(info):
    """Este pedido pode ser respondido só com o modelo próprio?"""
    if info.get("daily") or info.get("current") or not info.get("hourly"):
        return False
    if not set(info["hourly"]) <= VARS_PROPRIAS or info.get("forecast_days", 7) > 3:
        return False
    return ARMAZEM.pronto() and ARMAZEM.cobre(info["lats"], info["lons"])


def codigo_tempo(p, c, cape):
    """Código de tempo (WMO) aproximado a partir de chuva (mm/h), nuvens (%) e CAPE (J/kg)."""
    cond = [(p >= 0.8) & (cape >= 1000), p >= 7.6, p >= 2.5, (p >= 0.5) & (cape >= 500), p >= 0.5, p >= 0.1, c < 15, c < 40, c < 75]
    val = [95, 65, 63, 80, 61, 51, 0, 1, 2]
    return np.select(cond, val, default=3)


def probabilidade_chuva(chuva, nuv, cape):
    """ESTIMATIVA (o GFS não dá probabilidade): a partir da chuva prevista (±1 h), das nuvens e do CAPE. Arredonda de 5 em 5."""
    pad = np.pad(chuva, ((1, 1), (0, 0)), mode="edge")
    r = np.maximum(np.maximum(pad[:-2], pad[1:-1]), pad[2:])
    base = np.select([r >= 2.5, r >= 1.0, r >= 0.5, r >= 0.2, r >= 0.1, r >= 0.03, r >= 0.01], [90, 80, 70, 55, 45, 30, 20], 0)
    extra = np.where((base < 45) & (nuv >= 80) & (cape >= 500), 15, 0) + np.where((base < 45) & (nuv >= 90), 5, 0)
    return np.round(np.clip(base + extra, 0, 100) / 5) * 5


def responder(info, agora=None):
    """Monta a resposta no formato do Open-Meteo. Devolve (json_bytes, gzip_bytes)."""
    t_ini = time.time()
    arm = ARMAZEM
    with arm.lock:
        lat, lon = arm.lat, arm.lon
        tempos = sorted(set.intersection(*[set(arm.campos[n]) for n in gfs.CAMPOS]))
        campos = {n: [arm.campos[n][t] for t in tempos] for n in gfs.CAMPOS}
    lats, lons = np.array(info["lats"], float), np.array(info["lons"], float)
    n = len(lats)
    fi = (lat[0] - lats) / (lat[0] - lat[1])
    fj = (lons - lon[0]) / (lon[1] - lon[0])
    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat) - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(lon) - 2)
    wi, wj = np.clip(fi - i0, 0, 1), np.clip(fj - j0, 0, 1)

    def amostra(a):
        return (a[i0, j0] * (1 - wi) * (1 - wj) + a[i0, j0 + 1] * (1 - wi) * wj + a[i0 + 1, j0] * wi * (1 - wj) + a[i0 + 1, j0 + 1] * wi * wj).astype("float64")

    M = {nome: np.stack([amostra(m) for m in lista]) for nome, lista in campos.items()}      # (tempos, pontos)
    ts = np.array(tempos, dtype="float64")

    zi = _fuso(info.get("tz", "America/Sao_Paulo"))
    agora_loc = datetime.fromtimestamp(agora, zi) if agora else datetime.now(zi)
    ini = agora_loc.replace(hour=0, minute=0, second=0, microsecond=0)
    horas = [ini + timedelta(hours=k) for k in range(int(info.get("forecast_days", 2)) * 24)]
    h = np.array([x.timestamp() for x in horas])
    rotulos = [x.strftime("%Y-%m-%dT%H:%M") for x in horas]
    desloc = int(ini.utcoffset().total_seconds()) if ini.utcoffset() is not None else 0

    T = len(ts)
    idx = np.searchsorted(ts, h, side="right") - 1
    a0, a1 = np.clip(idx, 0, T - 1), np.clip(idx + 1, 0, T - 1)
    den = ts[a1] - ts[a0]
    w = np.where(den > 0, (h - ts[a0]) / np.where(den > 0, den, 1), 0.0)[:, None]      # fora do alcance: repete o valor mais próximo

    def tempo(nome):
        return M[nome][a0] * (1 - w) + M[nome][a1] * w                                  # (horas, pontos)

    u, v = tempo("u10"), tempo("v10")
    vel = np.hypot(u, v) * 3.6
    dire = (270 - np.degrees(np.arctan2(v, u))) % 360
    temp, nuv, cape, pres = tempo("t2m"), np.clip(tempo("tcc"), 0, 100), np.maximum(tempo("cape"), 0), tempo("msl")
    j = np.clip(np.searchsorted(ts, h, side="left"), 0, T - 1)
    chuva = np.maximum(M["prate"][j], 0)                                                 # taxa média do período que termina na hora (mm/h = mm na hora)
    serie = {
        "wind_speed_10m": vel, "wind_direction_10m": dire, "temperature_2m": temp, "precipitation": chuva,
        "weather_code": codigo_tempo(chuva, nuv, cape), "cape": cape, "cloud_cover": nuv, "pressure_msl": pres,
        "precipitation_probability": probabilidade_chuva(chuva, nuv, cape),
    }
    casas = {"weather_code": 0, "cape": 0, "cloud_cover": 0, "wind_direction_10m": 0, "precipitation": 2, "precipitation_probability": 0}
    ms = round((time.time() - t_ini) * 1000, 2)
    saida = []
    for k in range(n):
        horario = {"time": rotulos}
        for nome in info["hourly"]:
            col = np.nan_to_num(np.round(serie[nome][:, k], casas.get(nome, 1)), nan=0.0)
            horario[nome] = [int(x) for x in col] if nome in ("weather_code", "cape", "cloud_cover", "wind_direction_10m", "precipitation_probability") else col.tolist()
        saida.append({
            "latitude": round(float(lats[k]), 6), "longitude": round(float(lons[k]), 6), "generationtime_ms": ms,
            "utc_offset_seconds": desloc, "timezone": info.get("tz", "America/Sao_Paulo"), "timezone_abbreviation": "", "elevation": 0.0,
            "hourly_units": {x: UNIDADES[x] for x in ["time"] + list(info["hourly"])}, "hourly": horario,
        })
    corpo = json.dumps(saida[0] if n == 1 else saida, separators=(",", ":")).encode("utf-8")
    return corpo, gzip.compress(corpo, 5)


# ---------------------------------------------------------------- atualização automática
class Atualizador(threading.Thread):
    """A cada 20 min confere se saiu um ciclo novo em cada fonte (ECMWF e GFS) e incorpora."""

    def __init__(self):
        super().__init__(daemon=True)
        self.fontes = []
        if ecmwf is not None:
            self.fontes.append(("ecmwf", 2, ecmwf))
        self.fontes.append(("gfs", 1, gfs))

    def atualizar(self, nome, prioridade, mod):
        passos = list(range(0, HORAS + 1, 3))
        ciclo = mod.achar_ciclo(passos[-1])
        ts = int(ciclo.timestamp())
        if ARMAZEM.ciclos.get(nome) == ts:
            return
        # fonte de menor prioridade (GFS): não baixa se uma de maior prioridade (ECMWF) já cobre este ciclo ou um mais novo
        if any(p2 > prioridade and ARMAZEM.ciclos.get(n2, 0) >= ts for n2, p2, _ in self.fontes):
            ARMAZEM.ciclos[nome] = ts
            return
        dados = mod.montar(ciclo, passos)
        ARMAZEM.incorporar(dados, nome, prioridade)
        del dados
        gfs.log("previsão própria atualizada: %s · ciclo %s · origem dos horários: %s" % (nome.upper(), ciclo.strftime("%d/%m %Hz"), ARMAZEM.resumo()))

    def run(self):
        while True:
            espera = 1200
            for nome, prioridade, mod in self.fontes:
                try:
                    self.atualizar(nome, prioridade, mod)
                except Exception as e:
                    gfs.log("aviso: falha ao atualizar %s (%s: %s)" % (nome.upper(), type(e).__name__, e))
                    espera = 600
            time.sleep(espera)


def iniciar():
    if os.environ.get("PREVISAO_PROPRIA", "1") == "0":
        return None
    t = Atualizador()
    t.start()
    return t
