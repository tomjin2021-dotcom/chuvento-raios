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
                    if nome not in d:
                        continue                         # dados parciais (ex.: fonte estendida)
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

    def alcance_horas(self, agora=None):
        """Quantas horas à frente a temperatura prevista alcança (para saber se dá para responder 7 dias)."""
        with self.lock:
            if not self.campos["t2m"]:
                return 0.0
            return (max(self.campos["t2m"]) - (agora or time.time())) / 3600.0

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


CURRENT_OK = {"temperature_2m", "apparent_temperature", "relative_humidity_2m", "wind_speed_10m", "weather_code"}
DAILY_OK = {"weather_code", "temperature_2m_max", "temperature_2m_min", "precipitation_sum", "precipitation_probability_max", "sunrise", "sunset", "uv_index_max"}


def capaz(info):
    """A previsão própria SABE responder este tipo de pedido (mesmo que ainda esteja carregando)?"""
    la, lo = info["lats"], info["lons"]
    if not (min(la) >= gfs.LAT_S and max(la) <= gfs.LAT_N and min(lo) >= gfs.LON_W - 360 and max(lo) <= gfs.LON_E - 360):
        return False
    if info.get("hourly") and not info.get("daily") and not info.get("current"):
        return set(info["hourly"]) <= VARS_PROPRIAS and info.get("forecast_days", 7) <= 3
    if not info.get("hourly") and (info.get("daily") or info.get("current")):
        return len(la) == 1 and set(info.get("current_vars", [])) <= CURRENT_OK and set(info.get("daily_vars", [])) <= DAILY_OK and info.get("forecast_days", 7) <= 7
    return False


def pode(info):
    """Este pedido pode ser respondido só com o modelo próprio?"""
    if not ARMAZEM.pronto() or not ARMAZEM.cobre(info["lats"], info["lons"]):
        return False
    if info.get("hourly") and not info.get("daily") and not info.get("current"):       # grade do mapa / cartão das capitais
        return set(info["hourly"]) <= VARS_PROPRIAS and info.get("forecast_days", 7) <= 3
    if not info.get("hourly") and (info.get("daily") or info.get("current")):         # cartão de um ponto (clique, busca, localização)
        return (len(info["lats"]) == 1 and set(info.get("current_vars", [])) <= CURRENT_OK and set(info.get("daily_vars", [])) <= DAILY_OK
                and info.get("forecast_days", 7) <= 7 and ARMAZEM.alcance_horas() >= 150)
    return False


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
    if not info.get("hourly"):
        return responder_ponto(info, agora)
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



# ---------------------------------------------------------------- cartão de um ponto: agora + 7 dias
def fuso_auto(lat, lon):
    """Fuso aproximado pela longitude (o Open-Meteo descobre o fuso real; aqui é uma aproximação para o Brasil)."""
    off = -2 if lon >= -31 else -3 if lon >= -52 else -4 if lon >= -67.5 else -5
    return timezone(timedelta(hours=off))


def sol_nascer_por(lat, lon, dia, off_h):
    """Nascer e pôr do sol (hora local, minutos desde 00h) pela fórmula da NOAA; None em dia polar."""
    n = dia.timetuple().tm_yday
    g = 2 * math.pi / 365 * (n - 1 + 0.5)
    eq = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    la = math.radians(lat)
    c = math.cos(math.radians(90.833)) / (math.cos(la) * math.cos(decl)) - math.tan(la) * math.tan(decl)
    if c > 1 or c < -1:
        return None, None, decl
    ha = math.degrees(math.acos(c))
    return (720 - 4 * (lon + ha) - eq + off_h * 60), (720 - 4 * (lon - ha) - eq + off_h * 60), decl


def _hhmm(dia, minutos):
    t = datetime(dia.year, dia.month, dia.day) + timedelta(minutes=round(minutos))
    return t.strftime("%Y-%m-%dT%H:%M")


def responder_ponto(info, agora=None):
    """Cartão de um ponto no formato do Open-Meteo: current (agora) e daily (dias). Devolve (json_bytes, gzip_bytes)."""
    t_ini = time.time()
    lat0, lon0 = float(info["lats"][0]), float(info["lons"][0])
    arm = ARMAZEM
    with arm.lock:
        lat, lon = arm.lat, arm.lon
        brutos = {n: sorted(arm.campos[n].items()) for n in ("t2m", "d2m", "u10", "v10", "prate", "tcc", "cape")}
    fi = (lat[0] - lat0) / (lat[0] - lat[1])
    fj = (lon0 - lon[0]) / (lon[1] - lon[0])
    i0, j0 = min(max(int(math.floor(fi)), 0), len(lat) - 2), min(max(int(math.floor(fj)), 0), len(lon) - 2)
    wi, wj = min(max(fi - i0, 0.0), 1.0), min(max(fj - j0, 0.0), 1.0)

    def ponto(a):
        a = a.astype("float64")
        return float(a[i0, j0] * (1 - wi) * (1 - wj) + a[i0, j0 + 1] * (1 - wi) * wj + a[i0 + 1, j0] * wi * (1 - wj) + a[i0 + 1, j0 + 1] * wi * wj)

    S = {n: (np.array([t for t, _ in lst], float), np.array([ponto(a) for _, a in lst])) for n, lst in brutos.items() if lst}
    S = {n: tv for n, tv in S.items() if not np.isnan(tv[1]).all()}          # campo que veio todo vazio (ex.: sem orvalho no GFS) é ignorado
    linear = lambda n, h: np.interp(h, S[n][0], np.nan_to_num(S[n][1]))
    def degrau(n, h):
        t, v = S[n]
        return np.maximum(np.nan_to_num(v)[np.clip(np.searchsorted(t, h, side="left"), 0, len(t) - 1)], 0)

    nome_tz = info.get("tz", "America/Sao_Paulo")
    zi = fuso_auto(lat0, lon0) if nome_tz == "auto" else _fuso(nome_tz)
    agora = agora or time.time()
    agora_loc = datetime.fromtimestamp(agora, zi)
    ini = agora_loc.replace(hour=0, minute=0, second=0, microsecond=0)
    off_h = ini.utcoffset().total_seconds() / 3600 if ini.utcoffset() is not None else 0.0
    ndias = int(info.get("forecast_days", 7))
    horas = [ini + timedelta(hours=k) for k in range(ndias * 24)]
    h = np.array([x.timestamp() for x in horas])
    t, nuv, cape = linear("t2m", h), np.clip(linear("tcc", h), 0, 100), np.maximum(linear("cape", h), 0)
    chuva = degrau("prate", h)
    cod = codigo_tempo(chuva, nuv, cape)
    prob = probabilidade_chuva(chuva[:, None], nuv[:, None], cape[:, None])[:, 0]

    saida = {"latitude": round(lat0, 6), "longitude": round(lon0, 6), "generationtime_ms": 0.0,
             "utc_offset_seconds": int(off_h * 3600), "timezone": nome_tz, "timezone_abbreviation": "", "elevation": 0.0}
    if info.get("current"):
        na = np.array([agora])
        ta, td = float(linear("t2m", na)[0]), float(linear("d2m", na)[0]) if "d2m" in S else float("nan")
        u, v = float(linear("u10", na)[0]), float(linear("v10", na)[0])
        ur = (100 * math.exp(17.625 * td / (243.04 + td)) / math.exp(17.625 * ta / (243.04 + ta))) if td == td else 60.0
        ur = min(max(ur, 0.0), 100.0)
        e = ur / 100 * 6.105 * math.exp(17.27 * ta / (237.7 + ta))
        ms = math.hypot(u, v)
        ch, nv, cp = float(degrau("prate", na)[0]), float(np.clip(linear("tcc", na)[0], 0, 100)), float(max(linear("cape", na)[0], 0))
        valores = {"temperature_2m": round(ta, 1), "apparent_temperature": round(ta + 0.33 * e - 0.70 * ms - 4.0, 1),
                   "relative_humidity_2m": int(round(ur)), "wind_speed_10m": round(ms * 3.6, 1),
                   "weather_code": int(codigo_tempo(np.array([ch]), np.array([nv]), np.array([cp]))[0])}
        atual = {"time": agora_loc.strftime("%Y-%m-%dT%H:%M"), "interval": 900}
        for nm in info.get("current_vars", []):
            atual[nm] = valores[nm]
        saida["current"] = atual
    if info.get("daily"):
        sev = {95: 8, 65: 7, 63: 6, 81: 5, 80: 4, 61: 3, 51: 2}
        dias = {k: [] for k in ["time"] + list(info.get("daily_vars", []))}
        for d in range(ndias):
            sl = slice(24 * d, 24 * d + 24)
            dia = (ini + timedelta(days=d)).date()
            soma = float(chuva[sl].sum())
            chov = [int(c) for c, p in zip(cod[sl], chuva[sl]) if p >= 0.1]
            if soma >= 1.0 and chov:
                cd = max(chov, key=lambda c: sev.get(c, 0))
            else:
                mn = float(nuv[24 * d + 6:24 * d + 18].mean())
                cd = 0 if mn < 15 else 1 if mn < 40 else 2 if mn < 75 else 3
            nasc, poente, decl = sol_nascer_por(lat0, lon0, dia, off_h)
            mu = max(math.cos(math.radians(lat0) - decl), 0.0)
            nuv_meio = float(nuv[24 * d + 10:24 * d + 15].mean()) / 100
            uv = 14.0 * mu ** 2.4 * (1 - 0.75 * nuv_meio ** 3.4)
            vals = {"weather_code": cd, "temperature_2m_max": round(float(t[sl].max()), 1), "temperature_2m_min": round(float(t[sl].min()), 1),
                    "precipitation_sum": round(soma, 1), "precipitation_probability_max": int(prob[sl].max()),
                    "sunrise": _hhmm(dia, nasc) if nasc is not None else None, "sunset": _hhmm(dia, poente) if poente is not None else None,
                    "uv_index_max": round(uv, 1)}
            dias["time"].append(dia.isoformat())
            for nm in info.get("daily_vars", []):
                dias[nm].append(vals[nm])
        saida["daily"] = dias
    saida["generationtime_ms"] = round((time.time() - t_ini) * 1000, 2)
    corpo = json.dumps(saida, separators=(",", ":")).encode("utf-8")
    return corpo, gzip.compress(corpo, 5)


# ---------------------------------------------------------------- atualização automática
class Atualizador(threading.Thread):
    """A cada 20 min confere se saiu um ciclo novo em cada fonte (ECMWF e GFS) e incorpora."""

    def __init__(self):
        super().__init__(daemon=True)
        # GFS primeiro: é mais rápido (≈1 min) e deixa o mapa pronto logo após um reinício; o ECMWF (melhor) entra em seguida e vence no mesmo ciclo
        self.fontes = [("gfs", 1, gfs)]
        if ecmwf is not None:
            self.fontes.append(("ecmwf", 2, ecmwf))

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


class AtualizadorExt(threading.Thread):
    """Dias 4 a 8, em paralelo com o resto, para o cartão de 7 dias ficar pronto logo após um reinício."""

    def __init__(self):
        super().__init__(daemon=True)

    def run(self):
        while True:
            espera = 1200
            try:
                self.atualizar_ext()
            except Exception as e:
                gfs.log("aviso: falha na previsão estendida do ECMWF (%s: %s)" % (type(e).__name__, e))
                espera = 600
            time.sleep(espera)

    def atualizar_ext(self):
        """Dias 4 a 8 (de 6 em 6 h), só temperatura, chuva, nuvens e CAPE, do ciclo 00/12 mais recente do ECMWF."""
        ciclo = ecmwf.achar_ciclo_ext(ecmwf.PASSOS_EXT[-1])
        ts = int(ciclo.timestamp())
        if ARMAZEM.ciclos.get("ecmwf_ext") == ts:
            return
        dados = ecmwf.montar_estendido(ciclo)
        ARMAZEM.incorporar(dados, "ecmwf_ext", 2)
        del dados
        gfs.log("previsão estendida atualizada: ECMWF · ciclo %s · alcance %.0f h" % (ciclo.strftime("%d/%m %Hz"), ARMAZEM.alcance_horas()))


def iniciar():
    if os.environ.get("PREVISAO_PROPRIA", "1") == "0":
        return None
    t = Atualizador()
    t.start()
    if ecmwf is not None:
        AtualizadorExt().start()
    return t
