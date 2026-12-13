-- RiskPulse T1 card state: atomic de-duplicate + read + update (ADR-0006, ADR-0016).
--
-- This is the online twin of FeatureEngine.t1_snapshot / _apply_t1 in
-- riskpulse/features/engine.py and must stay in lock-step with it; the parity tests in
-- tests/integration/test_online_parity.py enforce that. Constants in double braces are
-- substituted from the feature spec when the script is loaded, so the script's SHA is
-- tied to the spec.
--
-- Floating point: the caller passes every transcendental value (log1p of the amount, sin
-- and cos of the hour angle). This script only adds, subtracts, multiplies and divides,
-- in the same order as the Python reference, so IEEE-754 makes the state bit-identical.
--
-- KEYS[1] card state   {{PREFIX}}t1:{c:<card>}
-- KEYS[2] de-dup key   {{PREFIX}}seen:{c:<card>}:<txn_id>
-- KEYS[3] decision    {{PREFIX}}dec:{c:<card>}:<txn_id>  (written by the scorer, ADR-0032)
-- ARGV    ts, amount_cents, log_amount, sin_hour, cos_hour, lat, lon, merchant,
--         merchant_country, device ("" = none), ecom ("1"/"0"), seen_ttl_ms, state_ttl_ms
--
-- Returns {"new"|"dup", <22 snapshot fields as strings>}: the card's state *before* this
-- transaction (T1Snapshot). A duplicate returns the snapshot stored at first delivery,
-- followed by its decision memo ("" if the first delivery's decision was never stored),
-- and changes nothing.

local stored = redis.call('GET', KEYS[2])
if stored then
  local out = cmsgpack.unpack(stored)
  out[1] = 'dup'
  out[#out + 1] = redis.call('GET', KEYS[3]) or ''
  return out
end

local ts = tonumber(ARGV[1])
local amount = tonumber(ARGV[2])
local la = tonumber(ARGV[3])
local sin_h = tonumber(ARGV[4])
local cos_h = tonumber(ARGV[5])
local lat = tonumber(ARGV[6])
local lon = tonumber(ARGV[7])
local merchant = ARGV[8]
local country = ARGV[9]
local device = ARGV[10]
local ecom = ARGV[11] == '1'

-- State layout (positional, to keep per-card memory small)
local N, FIRST, LAST, LLAT, LLON, MEAN, M2, SLAT, SLON, SSIN, SCOS = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
local W10, W1H, W24, RECENT, MERCH, DEVS, CTRY = 12, 13, 14, 15, 16, 17, 18
local NEWEST = -4611686018427387904 -- -(1 << 62), the BucketWindow sentinel

local raw = redis.call('GET', KEYS[1])
local c
if raw then
  c = cmsgpack.unpack(raw)
else
  c = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       {NEWEST}, {NEWEST}, {NEWEST}, {}, {}, {}, {}}
end

-- A window is {newest, b1, n1, a1, s1, b2, ...}: BucketWindow with its pruning rule.
local function wquery(w, width, k, ref)
  local cur = math.floor(ref / width)
  local lo = cur - k
  local n, a, s = 0, 0, 0
  for i = 2, #w, 4 do
    local b = w[i]
    if b > lo and b <= cur then
      n = n + w[i + 1]
      a = a + w[i + 2]
      s = s + w[i + 3]
    end
  end
  return n, a, s
end

local function wadd(w, width, k, t, amt, small)
  local b = math.floor(t / width)
  local found = false
  for i = 2, #w, 4 do
    if w[i] == b then
      w[i + 1] = w[i + 1] + 1
      w[i + 2] = w[i + 2] + amt
      w[i + 3] = w[i + 3] + small
      found = true
      break
    end
  end
  if not found then
    w[#w + 1] = b
    w[#w + 1] = 1
    w[#w + 1] = amt
    w[#w + 1] = small
  end
  if b > w[1] then
    w[1] = b
    if (#w - 1) / 4 > k then
      local out = {b}
      local lo = b - k
      for i = 2, #w, 4 do
        if w[i] > lo then
          out[#out + 1] = w[i]
          out[#out + 1] = w[i + 1]
          out[#out + 1] = w[i + 2]
          out[#out + 1] = w[i + 3]
        end
      end
      return out
    end
  end
  return w
end

local function contains(list, v)
  for i = 1, #list do
    if list[i] == v then return true end
  end
  return false
end

local function lru_touch(list, v, cap)
  local out = {v}
  for i = 1, #list do
    if list[i] ~= v and #out < cap then out[#out + 1] = list[i] end
  end
  return out
end

-- ---------------------------------------------------------------- snapshot (pre-state)
local c10, _, small10 = wquery(c[W10], {{W10_WIDTH}}, {{W10_K}}, ts)
local c1h, a1h = wquery(c[W1H], {{W1H_WIDTH}}, {{W1H_K}}, ts)
local c24, a24 = wquery(c[W24], {{W24_WIDTH}}, {{W24_K}}, ts)

local horizon = ts - {{DISTINCT_WINDOW}}
local recent = c[RECENT] -- {ts1, m1, ts2, m2, ...}, oldest first
local distinct, seen_m = 0, {}
for i = 1, #recent, 2 do
  if recent[i] > horizon and not seen_m[recent[i + 1]] then
    seen_m[recent[i + 1]] = true
    distinct = distinct + 1
  end
end

local function f(x) return string.format('%.17g', x) end
local function b(x) if x then return '1' else return '0' end end
local snap = {
  'new',
  f(c[N]), f(c[FIRST]), f(c[LAST]), f(c[LLAT]), f(c[LLON]), f(c[SLAT]), f(c[SLON]),
  f(c[MEAN]), f(c[M2]), f(c[SSIN]), f(c[SCOS]),
  f(c10), f(small10), f(c1h), f(a1h), f(c24), f(a24), f(distinct), f(#c[DEVS]),
  b(device ~= '' and contains(c[DEVS], device)),
  b(contains(c[MERCH], merchant)),
  b(contains(c[CTRY], country)),
}

-- ---------------------------------------------------------------- apply (same order as Python)
if c[N] == 0 then c[FIRST] = ts end
c[N] = c[N] + 1
local delta = la - c[MEAN]
c[MEAN] = c[MEAN] + delta / c[N]
c[M2] = c[M2] + delta * (la - c[MEAN])
if ts > c[LAST] then c[LAST] = ts end
c[LLAT] = lat
c[LLON] = lon
c[SLAT] = c[SLAT] + lat
c[SLON] = c[SLON] + lon
c[SSIN] = c[SSIN] + sin_h
c[SCOS] = c[SCOS] + cos_h
local small = 0
if amount < {{SMALL_CENTS}} then small = 1 end
c[W10] = wadd(c[W10], {{W10_WIDTH}}, {{W10_K}}, ts, amount, small)
c[W1H] = wadd(c[W1H], {{W1H_WIDTH}}, {{W1H_K}}, ts, amount, small)
c[W24] = wadd(c[W24], {{W24_WIDTH}}, {{W24_K}}, ts, amount, small)

-- recent merchants: drop entries at or before the horizon, append, cap (deque maxlen)
local kept = {}
for i = 1, #recent, 2 do
  if recent[i] > horizon or #kept > 0 then
    kept[#kept + 1] = recent[i]
    kept[#kept + 1] = recent[i + 1]
  end
end
kept[#kept + 1] = ts
kept[#kept + 1] = merchant
if #kept > 2 * {{DISTINCT_CAP}} then
  local trimmed = {}
  for i = #kept - 2 * {{DISTINCT_CAP}} + 1, #kept do trimmed[#trimmed + 1] = kept[i] end
  kept = trimmed
end
c[RECENT] = kept

c[MERCH] = lru_touch(c[MERCH], merchant, {{MERCHANTS_CAP}})
c[CTRY] = lru_touch(c[CTRY], country, {{COUNTRIES_CAP}})
if ecom and device ~= '' then
  c[DEVS] = lru_touch(c[DEVS], device, {{DEVICES_CAP}})
end

redis.call('SET', KEYS[1], cmsgpack.pack(c), 'PX', ARGV[13])
redis.call('SET', KEYS[2], cmsgpack.pack(snap), 'PX', ARGV[12])
return snap
